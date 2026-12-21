// CLI nativa leve do gpu-rar: .gpurar, Deflate e ZIP sem Python/torch.
//
// Carrega a biblioteca nativa do núcleo (gpurar_core.dll/.so/.dylib, C++ puro
// CPU) e, opcionalmente, a do CUDA (gpurar_cuda.dll/.so/.dylib, alg1/alg2 em
// GPU) via LoadLibraryA/GetProcAddress no Windows ou dlopen/dlsym no Unix, e
// chama a API C (gpurar_compress/decompress, deflate_compress/decompress,
// crc32). ZIP é escrito/lido em Rust usando o Deflate do core.

use std::ffi::{c_char, c_void, CStr, CString};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn LoadLibraryA(nome: *const c_char) -> *mut c_void;
    fn GetProcAddress(modulo: *mut c_void, nome: *const c_char) -> *mut c_void;
}

#[cfg(unix)]
#[cfg_attr(target_os = "linux", link(name = "dl"))]
extern "C" {
    fn dlopen(nome: *const c_char, flags: i32) -> *mut c_void;
    fn dlsym(modulo: *mut c_void, nome: *const c_char) -> *mut c_void;
}

#[cfg(unix)]
const RTLD_NOW: i32 = 2;

fn extensao_biblioteca() -> &'static str {
    if cfg!(target_os = "windows") {
        "dll"
    } else if cfg!(target_os = "macos") {
        "dylib"
    } else {
        "so"
    }
}

/// Nome do arquivo da biblioteca nativa conforme a plataforma.
fn nome_biblioteca(base: &str) -> String {
    format!("{base}.{}", extensao_biblioteca())
}

unsafe fn abrir_biblioteca(caminho: &str) -> *mut c_void {
    let c = match CString::new(caminho) {
        Ok(c) => c,
        Err(_) => return std::ptr::null_mut(),
    };
    #[cfg(windows)]
    {
        LoadLibraryA(c.as_ptr())
    }
    #[cfg(unix)]
    {
        dlopen(c.as_ptr(), RTLD_NOW)
    }
    #[cfg(not(any(windows, unix)))]
    {
        let _ = c;
        std::ptr::null_mut()
    }
}

type FnComp = unsafe extern "C" fn(*const u8, u64, u64, i32, *mut *mut u8, *mut u64) -> i32;
type FnDecompLimit = unsafe extern "C" fn(*const u8, u64, u64, *mut *mut u8, *mut u64) -> i32;
type FnDefComp = unsafe extern "C" fn(*const u8, u64, u64, *mut *mut u8, *mut u64) -> i32;
type FnDefDecompLimit = unsafe extern "C" fn(*const u8, u64, u64, *mut *mut u8, *mut u64) -> i32;
type FnCrc = unsafe extern "C" fn(*const u8, u64) -> u32;
type FnFree = unsafe extern "C" fn(*mut u8);
type FnErro = unsafe extern "C" fn() -> *const c_char;
type FnVer = unsafe extern "C" fn() -> *const c_char;

struct Core {
    comp: FnComp,
    decomp: FnDecompLimit,
    def_comp: FnDefComp,
    def_decomp: FnDefDecompLimit,
    crc: FnCrc,
    free: FnFree,
    erro: FnErro,
    ver: FnVer,
}

fn exe_dir() -> PathBuf {
    if let Ok(exe) = std::env::current_exe() {
        if let Some(p) = exe.parent() {
            return p.to_path_buf();
        }
    }
    PathBuf::from(".")
}

fn candidatos_dll(base: &str, env_var: &str) -> Vec<String> {
    let arquivo = nome_biblioteca(base);
    let mut v = Vec::new();
    if let Ok(p) = std::env::var(env_var) {
        v.push(p);
    }
    let dir = exe_dir();
    v.push(dir.join(&arquivo).to_string_lossy().to_string());
    for anc in [2usize, 3usize] {
        let mut p = dir.clone();
        for _ in 0..anc {
            if let Some(par) = p.parent() {
                p = par.to_path_buf();
            }
        }
        v.push(p.join(&arquivo).to_string_lossy().to_string());
    }
    v.push(format!("native/{arquivo}"));
    v.push(arquivo.clone());
    // no Unix, também aceita o prefixo "lib" (libgpurar_core.so etc.)
    if cfg!(unix) {
        let lib = format!("lib{arquivo}");
        v.push(dir.join(&lib).to_string_lossy().to_string());
        v.push(format!("native/{lib}"));
    }
    v
}

unsafe fn resolve(modulo: *mut c_void, nome: &str, dll: &str) -> Result<*mut c_void, String> {
    let c = CString::new(nome).unwrap();
    #[cfg(windows)]
    let p = GetProcAddress(modulo, c.as_ptr());
    #[cfg(unix)]
    let p = dlsym(modulo, c.as_ptr());
    #[cfg(not(any(windows, unix)))]
    let p = std::ptr::null_mut();
    if p.is_null() {
        Err(format!("símbolo {nome} não encontrado em {dll}"))
    } else {
        Ok(p)
    }
}

type FnDisponivel = unsafe extern "C" fn() -> i32;

/// Motor CUDA opcional (gpurar_cuda.dll): acelera .gpurar alg1/alg2.
struct CudaMotor {
    comp: FnComp,
    decomp: FnDecompLimit,
    free: FnFree,
    erro: FnErro,
    ver: FnVer,
    disponivel: FnDisponivel,
}

impl CudaMotor {
    fn carregar() -> Result<CudaMotor, String> {
        let mut ultimo = String::new();
        let arq = nome_biblioteca("gpurar_cuda");
        for cand in candidatos_dll("gpurar_cuda", "GPURAR_CUDA_DLL") {
            let m = unsafe { abrir_biblioteca(cand.as_str()) };
            if m.is_null() {
                ultimo = cand;
                continue;
            }
            let r = unsafe {
                (|| -> Result<CudaMotor, String> {
                    let dll = arq.as_str();
                    let comp: FnComp =
                        std::mem::transmute(resolve(m, "gpurar_cuda_gpurar_compress", dll)?);
                    let decomp: FnDecompLimit = std::mem::transmute(resolve(
                        m,
                        "gpurar_cuda_gpurar_decompress_limit",
                        dll,
                    )?);
                    let free: FnFree = std::mem::transmute(resolve(m, "gpurar_cuda_free", dll)?);
                    let erro: FnErro =
                        std::mem::transmute(resolve(m, "gpurar_cuda_ultimo_erro", dll)?);
                    let ver: FnVer = std::mem::transmute(resolve(m, "gpurar_cuda_versao", dll)?);
                    let disponivel: FnDisponivel =
                        std::mem::transmute(resolve(m, "gpurar_cuda_disponivel", dll)?);
                    Ok(CudaMotor { comp, decomp, free, erro, ver, disponivel })
                })()
            };
            match r {
                Ok(motor) => return Ok(motor),
                Err(_) => return Err(format!("{arq} inválida ({ultimo})")),
            }
        }
        Err(format!(
            "{arq} não encontrada (tentado: {ultimo}); compile o núcleo CUDA (tools/build_gpurar_cuda.ps1 no Windows, tools/build_native_unix.sh no Unix) ou defina GPURAR_CUDA_DLL"
        ))
    }

    fn ultimo_erro(&self) -> String {
        unsafe {
            let p = (self.erro)();
            if p.is_null() { "erro desconhecido".to_string() } else { CStr::from_ptr(p).to_string_lossy().to_string() }
        }
    }

    fn versao(&self) -> String {
        unsafe {
            let p = (self.ver)();
            if p.is_null() { "?".to_string() } else { CStr::from_ptr(p).to_string_lossy().to_string() }
        }
    }

    fn pegar(&self, ptr: *mut u8, len: u64) -> Vec<u8> {
        let out = unsafe { std::slice::from_raw_parts(ptr, len as usize).to_vec() };
        unsafe { (self.free)(ptr) };
        out
    }

    fn comprimir(&self, dados: &[u8], chunk: u64, alg: i32) -> Result<Vec<u8>, String> {
        let mut ptr: *mut u8 = std::ptr::null_mut();
        let mut len: u64 = 0;
        let rc = unsafe { (self.comp)(dados.as_ptr(), dados.len() as u64, chunk, alg, &mut ptr, &mut len) };
        if rc != 0 { return Err(self.ultimo_erro()); }
        Ok(self.pegar(ptr, len))
    }

    fn descomprimir(&self, dados: &[u8], limite: u64) -> Result<Vec<u8>, String> {
        let mut ptr: *mut u8 = std::ptr::null_mut();
        let mut len: u64 = 0;
        let rc = unsafe {
            (self.decomp)(dados.as_ptr(), dados.len() as u64, limite, &mut ptr, &mut len)
        };
        if rc != 0 { return Err(self.ultimo_erro()); }
        Ok(self.pegar(ptr, len))
    }
}

impl Core {
    fn carregar() -> Result<Core, String> {
        let mut ultimo_erro = String::new();
        let mut modulo: *mut c_void = std::ptr::null_mut();
        let arq = nome_biblioteca("gpurar_core");
        for cand in candidatos_dll("gpurar_core", "GPURAR_CORE_DLL") {
            let m = unsafe { abrir_biblioteca(cand.as_str()) };
            if !m.is_null() {
                modulo = m;
                break;
            }
            ultimo_erro = cand;
        }
        if modulo.is_null() {
            return Err(format!(
                "não foi possível carregar {arq} (tentado: {ultimo_erro}); compile o núcleo (tools/build_gpurar_core.ps1 no Windows, tools/build_native_unix.sh no Unix) ou defina GPURAR_CORE_DLL"
            ));
        }
        unsafe {
            let dll = arq.as_str();
            let comp: FnComp = std::mem::transmute(resolve(modulo, "gpurar_core_gpurar_compress", dll)?);
            let decomp: FnDecompLimit = std::mem::transmute(resolve(
                modulo,
                "gpurar_core_gpurar_decompress_limit",
                dll,
            )?);
            let def_comp: FnDefComp =
                std::mem::transmute(resolve(modulo, "gpurar_core_deflate_compress", dll)?);
            let def_decomp: FnDefDecompLimit = std::mem::transmute(resolve(
                modulo,
                "gpurar_core_deflate_decompress_limit",
                dll,
            )?);
            let crc: FnCrc = std::mem::transmute(resolve(modulo, "gpurar_core_crc32", dll)?);
            let free: FnFree = std::mem::transmute(resolve(modulo, "gpurar_core_free", dll)?);
            let erro: FnErro = std::mem::transmute(resolve(modulo, "gpurar_core_ultimo_erro", dll)?);
            let ver: FnVer = std::mem::transmute(resolve(modulo, "gpurar_core_versao", dll)?);
            Ok(Core { comp, decomp, def_comp, def_decomp, crc, free, erro, ver })
        }
    }

    fn ultimo_erro(&self) -> String {
        unsafe {
            let p = (self.erro)();
            if p.is_null() { "erro desconhecido".to_string() } else { CStr::from_ptr(p).to_string_lossy().to_string() }
        }
    }

    fn versao(&self) -> String {
        unsafe {
            let p = (self.ver)();
            if p.is_null() { "?".to_string() } else { CStr::from_ptr(p).to_string_lossy().to_string() }
        }
    }

    fn pegar(&self, ptr: *mut u8, len: u64) -> Vec<u8> {
        let out = unsafe { std::slice::from_raw_parts(ptr, len as usize).to_vec() };
        unsafe { (self.free)(ptr) };
        out
    }

    fn comprimir(&self, dados: &[u8], chunk: u64, alg: i32) -> Result<Vec<u8>, String> {
        let mut ptr: *mut u8 = std::ptr::null_mut();
        let mut len: u64 = 0;
        let rc = unsafe { (self.comp)(dados.as_ptr(), dados.len() as u64, chunk, alg, &mut ptr, &mut len) };
        if rc != 0 { return Err(self.ultimo_erro()); }
        Ok(self.pegar(ptr, len))
    }

    fn descomprimir(&self, dados: &[u8], limite: u64) -> Result<Vec<u8>, String> {
        let mut ptr: *mut u8 = std::ptr::null_mut();
        let mut len: u64 = 0;
        let rc = unsafe {
            (self.decomp)(dados.as_ptr(), dados.len() as u64, limite, &mut ptr, &mut len)
        };
        if rc != 0 { return Err(self.ultimo_erro()); }
        Ok(self.pegar(ptr, len))
    }

    fn deflate_compress(&self, dados: &[u8], chunk: u64) -> Result<Vec<u8>, String> {
        let mut ptr: *mut u8 = std::ptr::null_mut();
        let mut len: u64 = 0;
        let rc = unsafe { (self.def_comp)(dados.as_ptr(), dados.len() as u64, chunk, &mut ptr, &mut len) };
        if rc != 0 { return Err(self.ultimo_erro()); }
        Ok(self.pegar(ptr, len))
    }

    fn deflate_decompress(&self, dados: &[u8], limite: u64) -> Result<Vec<u8>, String> {
        let mut ptr: *mut u8 = std::ptr::null_mut();
        let mut len: u64 = 0;
        let rc = unsafe {
            (self.def_decomp)(dados.as_ptr(), dados.len() as u64, limite, &mut ptr, &mut len)
        };
        if rc != 0 { return Err(self.ultimo_erro()); }
        Ok(self.pegar(ptr, len))
    }

    fn crc32(&self, dados: &[u8]) -> u32 {
        unsafe { (self.crc)(dados.as_ptr(), dados.len() as u64) }
    }
}

fn json_esc(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn ajuda() -> &'static str {
    "gpurar-native — CLI nativa leve do gpu-rar (sem Python/torch)

Uso:
  gpurar-native --version | --help
  gpurar-native compress <entrada> [-o saida] [--chunk-mib N] [--algoritmo 1|2] [--motor auto|cpu|cuda] [--json]
  gpurar-native decompress <entrada> [-o saida] [--motor auto|cpu|cuda] [--json]
  gpurar-native deflate <entrada> [-o saida] [--chunk-mib N] [--json]
  gpurar-native inflate <entrada> [-o saida] [--json]
  gpurar-native zip <arquivos...> [-o saida.zip] [--metodo auto|deflate|stored] [--chunk-mib N] [--json]
  gpurar-native unzip <arquivo.zip> [-o pasta] [--json]

Comandos:
  compress/decompress  formato .gpurar (alg 2 = bwt+mtf+rle+huf, padrão)
  deflate/inflate      Deflate cru (RFC 1951), compatível com zlib
  zip/unzip            contêiner ZIP com o Deflate nativo

Opções:
  -o, --saida <caminho>  arquivo (ou pasta no unzip) de saída
  --chunk-mib <N>        tamanho do chunk em MiB (default 1.0)
  --algoritmo <1|2>      algoritmo do .gpurar (default 2)
  --metodo <auto|deflate|stored>  método do zip (default auto)
  --motor <auto|cpu|cuda>  motor do .gpurar (default auto: CUDA em arquivos
                           >= 1 MiB comprimindo / >= 256 KiB descomprimindo)
  --limite-mib <N>       limite de expansão em MiB para decompress/inflate/
                           unzip (default 1024; protege contra zip bombs)
  --json                 imprime uma linha JSON com o resultado
  GPURAR_CORE_DLL        caminho alternativo para a biblioteca do núcleo
  GPURAR_CUDA_DLL        caminho alternativo para a biblioteca CUDA
"
}

struct Args {
    comando: String,
    entradas: Vec<String>,
    saida: Option<String>,
    chunk_mib: f64,
    algoritmo: i32,
    metodo: String,
    motor: String,
    limite_mib: u64,
    json: bool,
}

const LIMIAR_CUDA_COMP: usize = 1 << 20;   // 1 MiB
const LIMIAR_CUDA_DECOMP: usize = 256 << 10; // 256 KiB

fn parse_args(argv: &[String]) -> Result<Args, String> {
    if argv.is_empty() || argv.iter().any(|a| a == "-h" || a == "--help") {
        return Err(String::new());
    }
    if argv.iter().any(|a| a == "--version" || a == "-V") {
        return Err("__version__".to_string());
    }
    let comando = argv[0].clone();
    if !matches!(comando.as_str(), "compress" | "decompress" | "deflate" | "inflate" | "zip" | "unzip") {
        return Err(format!("comando desconhecido: {comando} (use --help)"));
    }
    let mut pos: Vec<String> = Vec::new();
    let mut saida = None;
    let mut chunk_mib = 1.0f64;
    let mut algoritmo = 2i32;
    let mut metodo = "auto".to_string();
    let mut motor = "auto".to_string();
    let mut limite_mib: u64 = 1024;
    let mut json = false;
    let mut i = 1;
    while i < argv.len() {
        match argv[i].as_str() {
            "-o" | "--saida" => {
                i += 1;
                if i >= argv.len() { return Err("faltou valor para -o/--saida".to_string()); }
                saida = Some(argv[i].clone());
            }
            "--chunk-mib" => {
                i += 1;
                if i >= argv.len() { return Err("faltou valor para --chunk-mib".to_string()); }
                chunk_mib = argv[i].parse().map_err(|_| "chunk-mib inválido".to_string())?;
            }
            "--algoritmo" => {
                i += 1;
                if i >= argv.len() { return Err("faltou valor para --algoritmo".to_string()); }
                algoritmo = argv[i].parse().map_err(|_| "algoritmo inválido".to_string())?;
            }
            "--metodo" => {
                i += 1;
                if i >= argv.len() { return Err("faltou valor para --metodo".to_string()); }
                metodo = argv[i].clone();
                if !matches!(metodo.as_str(), "auto" | "deflate" | "stored") {
                    return Err("metodo deve ser auto, deflate ou stored".to_string());
                }
            }
            "--motor" => {
                i += 1;
                if i >= argv.len() { return Err("faltou valor para --motor".to_string()); }
                motor = argv[i].clone();
                if !matches!(motor.as_str(), "auto" | "cpu" | "cuda") {
                    return Err("motor deve ser auto, cpu ou cuda".to_string());
                }
            }
            "--limite-mib" => {
                i += 1;
                if i >= argv.len() { return Err("faltou valor para --limite-mib".to_string()); }
                limite_mib = argv[i].parse().map_err(|_| "limite-mib inválido".to_string())?;
                if limite_mib == 0 { return Err("limite-mib deve ser >= 1".to_string()); }
            }
            "--json" => json = true,
            a if a.starts_with('-') => return Err(format!("opção desconhecida: {a}")),
            a => pos.push(a.to_string()),
        }
        i += 1;
    }
    if comando == "zip" {
        if pos.is_empty() { return Err("informe ao menos um arquivo para o zip".to_string()); }
    } else if pos.len() != 1 {
        return Err("informe exatamente um arquivo de entrada".to_string());
    }
    if algoritmo != 1 && algoritmo != 2 { return Err("algoritmo deve ser 1 ou 2".to_string()); }
    if !(chunk_mib > 0.0) { return Err("chunk-mib deve ser > 0".to_string()); }
    if chunk_mib > 16.0 { return Err("chunk-mib deve ser <= 16 (limite do núcleo nativo)".to_string()); }
    Ok(Args { comando, entradas: pos, saida, chunk_mib, algoritmo, metodo, motor, limite_mib, json })
}

fn emitir_final(
    comando: &str, dados_len: usize, out_len: usize, saida: &str, razao: f64, mib_s: f64,
    tempo_ms: f64, motor: &str, texto: &str, json: bool, extra_json: &str,
) {
    if json {
        let campo_extra = if extra_json.is_empty() { String::new() } else { format!(", {extra_json}") };
        println!(
            "{{\"ok\": true, \"comando\": \"{}\", \"formato\": \"{}\", \"saida\": \"{}\", \"entrada_bytes\": {}, \"saida_bytes\": {}, \"razao\": {:.4}, \"tempo_ms\": {:.2}, \"mib_s\": {:.2}, \"motor\": \"{}\"{}}}",
            comando,
            if comando == "zip" || comando == "unzip" { "zip" } else if comando == "compress" || comando == "decompress" { "gpurar" } else { "deflate" },
            json_esc(saida),
            dados_len, out_len, razao, tempo_ms, mib_s, json_esc(motor), campo_extra
        );
    } else {
        println!("{texto}");
    }
}

fn rodar(args: &Args, core: &Core) -> Result<(), String> {
    let chunk = ((args.chunk_mib * (1024.0 * 1024.0)) as u64).max(1);
    let limite_bytes = args.limite_mib.saturating_mul(1024 * 1024);
    let t0 = Instant::now();
    match args.comando.as_str() {
        "compress" | "decompress" | "deflate" | "inflate" => {
            let entrada = &args.entradas[0];
            let dados = fs::read(entrada).map_err(|e| format!("erro lendo {entrada}: {e}"))?;
            let eh_compress = args.comando == "compress" || args.comando == "deflate";
            let eh_gpurar = args.comando == "compress" || args.comando == "decompress";
            // motor CUDA opcional para .gpurar: --motor cuda força; auto usa
            // GPU acima dos limiares (1 MiB comprimindo / 256 KiB descomprimindo)
            let cuda: Option<CudaMotor> = if eh_gpurar && args.motor != "cpu" {
                let quer = args.motor == "cuda"
                    || (args.comando == "compress" && dados.len() >= LIMIAR_CUDA_COMP)
                    || (args.comando == "decompress" && dados.len() >= LIMIAR_CUDA_DECOMP);
                if quer {
                    match CudaMotor::carregar() {
                        Ok(m) => {
                            if unsafe { (m.disponivel)() } != 0 {
                                Some(m)
                            } else if args.motor == "cuda" {
                                return Err("motor CUDA solicitado, mas nenhum device CUDA está disponível".to_string());
                            } else {
                                None
                            }
                        }
                        Err(e) => {
                            if args.motor == "cuda" { return Err(e); } else { None }
                        }
                    }
                } else {
                    None
                }
            } else {
                None
            };
            let out = match args.comando.as_str() {
                "compress" => match &cuda {
                    Some(g) => g.comprimir(&dados, chunk, args.algoritmo)?,
                    None => core.comprimir(&dados, chunk, args.algoritmo)?,
                },
                "decompress" => match &cuda {
                    Some(g) => g.descomprimir(&dados, limite_bytes)?,
                    None => core.descomprimir(&dados, limite_bytes)?,
                },
                "deflate" => core.deflate_compress(&dados, chunk)?,
                _ => core.deflate_decompress(&dados, limite_bytes)?,
            };
            let (motor_txt, versao_core) = match &cuda {
                Some(g) => ("nativo CUDA", g.versao()),
                None => ("nativo CPU", core.versao()),
            };
            let dt = t0.elapsed().as_secs_f64();
            let in_len = dados.len() as f64;
            let out_len = out.len() as f64;
            let saida: PathBuf = match &args.saida {
                Some(s) => PathBuf::from(s),
                None => {
                    let p = PathBuf::from(entrada);
                    match args.comando.as_str() {
                        "compress" => PathBuf::from(format!("{entrada}.gpurar")),
                        "decompress" => {
                            if p.extension().and_then(|e| e.to_str()) == Some("gpurar") {
                                p.with_extension("")
                            } else {
                                PathBuf::from(format!("{entrada}.out"))
                            }
                        }
                        "deflate" => PathBuf::from(format!("{entrada}.deflate")),
                        _ => {
                            if matches!(p.extension().and_then(|e| e.to_str()), Some("deflate") | Some("z") | Some("raw")) {
                                p.with_extension("")
                            } else {
                                PathBuf::from(format!("{entrada}.out"))
                            }
                        }
                    }
                }
            };
            fs::write(&saida, &out).map_err(|e| format!("erro escrevendo {}: {e}", saida.display()))?;
            let (razao, mib_s) = if eh_compress {
                (if out_len > 0.0 { in_len / out_len } else { 0.0 }, if dt > 0.0 { in_len / (1 << 20) as f64 / dt } else { 0.0 })
            } else {
                (if in_len > 0.0 { out_len / in_len } else { 0.0 }, if dt > 0.0 { out_len / (1 << 20) as f64 / dt } else { 0.0 })
            };
            let tempo_ms = dt * 1000.0;
            let txt = if eh_compress {
                format!(
                    "{} -> {}: {} -> {} bytes (razão {:.2}x, {:.1} MiB/s, {:.1} ms, {}, core {})",
                    entrada, saida.display(), dados.len(), out.len(), razao, mib_s, tempo_ms, motor_txt, versao_core
                )
            } else {
                format!(
                    "{} -> {}: {} -> {} bytes ({:.1} MiB/s, {:.1} ms, {}, core {})",
                    entrada, saida.display(), dados.len(), out.len(), mib_s, tempo_ms, motor_txt, versao_core
                )
            };
            let extra = format!(
                "\"entrada\": \"{}\", \"algoritmo\": {}, \"chunk_mib\": {}",
                json_esc(entrada), args.algoritmo, args.chunk_mib
            );
            let motor_json = if cuda.is_some() {
                format!("nativo_cuda_core_{versao_core}")
            } else {
                format!("nativo_cpu_core_{versao_core}")
            };
            emitir_final(&args.comando, dados.len(), out.len(), &saida.to_string_lossy(),
                         razao, mib_s, tempo_ms, &motor_json, &txt, args.json, &extra);
            Ok(())
        }
        "zip" => {
            let mut buf: Vec<u8> = Vec::new();
            let mut central: Vec<u8> = Vec::new();
            let mut nomes: Vec<String> = Vec::new();
            let mut total_in: usize = 0;
            // nome, metodo, crc, csize, usize, offset
            let mut infos: Vec<(String, u16, u32, u32, u32, u32)> = Vec::new();
            let date: u16 = ((2026 - 1980) << 9) | (12 << 5) | 20;
            for ent in &args.entradas {
                if infos.len() >= 0xFFFE { return Err("ZIP com entradas demais (limite 65534)".to_string()); }
                let p = Path::new(ent);
                let nome = p.file_name().and_then(|n| n.to_str()).ok_or_else(|| format!("nome inválido: {ent}"))?.to_string();
                if nomes.contains(&nome) { return Err(format!("nome duplicado no ZIP: {nome}")); }
                let dados = fs::read(p).map_err(|e| format!("erro lendo {ent}: {e}"))?;
                if dados.len() > 0xFFFFFFFE || nome.len() > 0xFFFF { return Err(format!("entrada grande demais para ZIP: {ent}")); }
                total_in += dados.len();
                let comp = core.deflate_compress(&dados, chunk)?;
                let (metodo, payload): (u16, &[u8]) = if args.metodo == "stored" || (args.metodo == "auto" && comp.len() >= dados.len()) || comp.len() > 0xFFFFFFFF {
                    (0, &dados)
                } else {
                    (8, &comp)
                };
                let crc = core.crc32(&dados);
                if buf.len() > 0xFFFFFFFF - 30 - nome.len() - payload.len() {
                    return Err("ZIP excede 4 GiB (ZIP64 não suportado)".to_string());
                }
                let off = buf.len() as u32;
                let nb = nome.as_bytes();
                buf.extend_from_slice(&0x04034B50u32.to_le_bytes());
                buf.extend_from_slice(&20u16.to_le_bytes());
                buf.extend_from_slice(&0x0800u16.to_le_bytes()); // UTF-8
                buf.extend_from_slice(&metodo.to_le_bytes());
                buf.extend_from_slice(&0u16.to_le_bytes());
                buf.extend_from_slice(&date.to_le_bytes());
                buf.extend_from_slice(&crc.to_le_bytes());
                buf.extend_from_slice(&(payload.len() as u32).to_le_bytes());
                buf.extend_from_slice(&(dados.len() as u32).to_le_bytes());
                buf.extend_from_slice(&(nb.len() as u16).to_le_bytes());
                buf.extend_from_slice(&0u16.to_le_bytes());
                buf.extend_from_slice(nb);
                buf.extend_from_slice(payload);
                infos.push((nome.clone(), metodo, crc, payload.len() as u32, dados.len() as u32, off));
                nomes.push(nome);
            }
            let cd_off = buf.len() as u32;
            for (nome, met, crc, csize, usize_, off) in &infos {
                let nb = nome.as_bytes();
                central.extend_from_slice(&0x02014B50u32.to_le_bytes());
                central.extend_from_slice(&20u16.to_le_bytes());
                central.extend_from_slice(&20u16.to_le_bytes());
                central.extend_from_slice(&0x0800u16.to_le_bytes());
                central.extend_from_slice(&met.to_le_bytes());
                central.extend_from_slice(&0u16.to_le_bytes());
                central.extend_from_slice(&date.to_le_bytes());
                central.extend_from_slice(&crc.to_le_bytes());
                central.extend_from_slice(&csize.to_le_bytes());
                central.extend_from_slice(&usize_.to_le_bytes());
                central.extend_from_slice(&(nb.len() as u16).to_le_bytes());
                central.extend_from_slice(&0u16.to_le_bytes());
                central.extend_from_slice(&0u16.to_le_bytes());
                central.extend_from_slice(&0u16.to_le_bytes());
                central.extend_from_slice(&0u16.to_le_bytes());
                central.extend_from_slice(&0u32.to_le_bytes());
                central.extend_from_slice(&off.to_le_bytes());
                central.extend_from_slice(nb);
            }
            let cd_size = central.len() as u32;
            buf.extend_from_slice(&central);
            let n = infos.len() as u16;
            buf.extend_from_slice(&0x06054B50u32.to_le_bytes());
            buf.extend_from_slice(&0u16.to_le_bytes());
            buf.extend_from_slice(&0u16.to_le_bytes());
            buf.extend_from_slice(&n.to_le_bytes());
            buf.extend_from_slice(&n.to_le_bytes());
            buf.extend_from_slice(&cd_size.to_le_bytes());
            buf.extend_from_slice(&cd_off.to_le_bytes());
            buf.extend_from_slice(&0u16.to_le_bytes());
            let out_path = match &args.saida {
                Some(s) => PathBuf::from(s),
                None => PathBuf::from(format!("{}.zip", args.entradas[0])),
            };
            fs::write(&out_path, &buf).map_err(|e| format!("erro escrevendo {}: {e}", out_path.display()))?;
            let dt = t0.elapsed().as_secs_f64();
            let tempo_ms = dt * 1000.0;
            let razao = if !buf.is_empty() { total_in as f64 / buf.len() as f64 } else { 0.0 };
            let mib_s = if dt > 0.0 { total_in as f64 / (1 << 20) as f64 / dt } else { 0.0 };
            let txt = format!(
                "{} arquivo(s) -> {}: {} -> {} bytes (razão {:.2}x, {:.1} MiB/s, {:.1} ms, nativo CPU)",
                infos.len(), out_path.display(), total_in, buf.len(), razao, mib_s, tempo_ms
            );
            let entradas_json: Vec<String> = args.entradas.iter().map(|e| format!("\"{}\"", json_esc(e))).collect();
            let nomes_json: Vec<String> = nomes.iter().map(|e| format!("\"{}\"", json_esc(e))).collect();
            let extra = format!(
                "\"entrada\": [{}], \"entradas\": [{}], \"metodo\": \"{}\", \"chunk_mib\": {}",
                entradas_json.join(", "), nomes_json.join(", "), args.metodo, args.chunk_mib
            );
            emitir_final("zip", total_in, buf.len(), &out_path.to_string_lossy(), razao, mib_s,
                         tempo_ms, &format!("nativo_cpu_core_{}", core.versao()), &txt, args.json, &extra);
            Ok(())
        }
        "unzip" => {
            let entrada = &args.entradas[0];
            let blob = fs::read(entrada).map_err(|e| format!("erro lendo {entrada}: {e}"))?;
            let out_dir = match &args.saida {
                Some(s) => PathBuf::from(s),
                None => {
                    let p = Path::new(entrada);
                    match p.file_stem().and_then(|s| s.to_str()) {
                        Some(s) if !s.is_empty() => PathBuf::from(s),
                        _ => PathBuf::from("extraido"),
                    }
                }
            };
            fs::create_dir_all(&out_dir).map_err(|e| format!("erro criando {}: {e}", out_dir.display()))?;
            // localiza EOCD
            let lenb = blob.len();
            if lenb < 22 { return Err("ZIP curto".to_string()); }
            let ini = lenb.saturating_sub(22 + 65535);
            let mut eocd = None;
            let mut p = lenb - 22;
            loop {
                if p >= ini && p + 22 <= lenb && &blob[p..p + 4] == b"PK\x05\x06" {
                    let clen = u16::from_le_bytes([blob[p + 20], blob[p + 21]]) as usize;
                    if p + 22 + clen == lenb { eocd = Some(p); break; }
                }
                if p == ini { break; }
                p -= 1;
            }
            let eo = eocd.ok_or_else(|| "EOCD do ZIP não encontrado".to_string())?;
            let u16at = |o: usize| -> u16 { u16::from_le_bytes([blob[o], blob[o + 1]]) };
            let u32at = |o: usize| -> u32 { u32::from_le_bytes([blob[o], blob[o + 1], blob[o + 2], blob[o + 3]]) };
            let n_total = u16at(eo + 10) as usize;
            let cd_size = u32at(eo + 12) as usize;
            let cd_off = u32at(eo + 16) as usize;
            if cd_off + cd_size > lenb { return Err("diretório central fora do ZIP".to_string()); }
            let mut q = cd_off;
            let mut arquivos: Vec<String> = Vec::new();
            let mut total_out: usize = 0;
            let out_raiz = out_dir.clone();
            for _ in 0..n_total {
                if q + 46 > cd_off + cd_size || &blob[q..q + 4] != b"PK\x01\x02" {
                    return Err("entrada central inválida".to_string());
                }
                let method = u16at(q + 10);
                let crc = u32at(q + 16);
                let csize = u32at(q + 20) as usize;
                let usize_ = u32at(q + 24) as usize;
                let nlen = u16at(q + 28) as usize;
                let elen = u16at(q + 30) as usize;
                let clen = u16at(q + 32) as usize;
                let ho = u32at(q + 42) as usize;
                if q + 46 + nlen > cd_off + cd_size { return Err("entrada central truncada".to_string()); }
                let nome = String::from_utf8_lossy(&blob[q + 46..q + 46 + nlen]).to_string();
                q += 46 + nlen + elen + clen;
                if nome.ends_with('/') { continue; }
                if ho + 30 > lenb || &blob[ho..ho + 4] != b"PK\x03\x04" {
                    return Err(format!("cabeçalho local inválido em {nome:?}"));
                }
                if csize == 0xFFFFFFFF || usize_ == 0xFFFFFFFF || ho == 0xFFFFFFFF {
                    return Err("ZIP64 não suportado".to_string());
                }
                // limite de expansão (anti zip bomb): declarado por entrada e total
                if (usize_ as u64) > limite_bytes
                    || (total_out as u64).saturating_add(usize_ as u64) > limite_bytes
                {
                    return Err(format!(
                        "limite de extração excedido (zip bomb?): {nome:?} ({} bytes; limite {} MiB)",
                        usize_, args.limite_mib
                    ));
                }
                let lnlen = u16at(ho + 26) as usize;
                let lelen = u16at(ho + 28) as usize;
                let data_off = ho + 30 + lnlen + lelen;
                if data_off + csize > lenb { return Err("dados fora do ZIP".to_string()); }
                let comp = &blob[data_off..data_off + csize];
                let dados: Vec<u8> = match method {
                    0 => comp.to_vec(),
                    // inflate limitado ao tamanho declarado da entrada: se o
                    // stream expandir alem disso, aborta sem alocar o excesso
                    8 => core.deflate_decompress(comp, usize_ as u64)?,
                    _ => return Err(format!("método ZIP não suportado ({method}) em {nome:?}")),
                };
                if dados.len() != usize_ { return Err(format!("entrada {nome:?} decodificou {} != {}", dados.len(), usize_)); }
                if core.crc32(&dados) != crc { return Err(format!("CRC32 não confere em {nome:?}")); }
                // caminho seguro: sem absoluto, drive, '..'
                let nome_norm = nome.replace('\\', "/");
                if nome_norm.starts_with('/') || nome_norm.contains(':') ||
                    nome_norm.split('/').any(|seg| seg.is_empty() || seg == "." || seg == "..") {
                    return Err(format!("caminho inseguro no ZIP: {nome:?}"));
                }
                let mut destino = out_raiz.clone();
                for seg in nome_norm.split('/') {
                    if seg == "." || seg == ".." || seg.is_empty() { return Err(format!("caminho inseguro no ZIP: {nome:?}")); }
                    destino.push(seg);
                }
                if let Some(par) = destino.parent() {
                    fs::create_dir_all(par).map_err(|e| format!("erro criando pasta: {e}"))?;
                }
                fs::write(&destino, &dados).map_err(|e| format!("erro escrevendo {}: {e}", destino.display()))?;
                total_out += dados.len();
                arquivos.push(nome);
            }
            let dt = t0.elapsed().as_secs_f64();
            let tempo_ms = dt * 1000.0;
            let mib_s = if dt > 0.0 { total_out as f64 / (1 << 20) as f64 / dt } else { 0.0 };
            let txt = format!(
                "{} -> {}/: {} arquivo(s), {} -> {} bytes ({:.1} MiB/s, {:.1} ms, nativo CPU)",
                entrada, out_dir.display(), arquivos.len(), blob.len(), total_out, mib_s, tempo_ms
            );
            let arqs_json: Vec<String> = arquivos.iter().map(|e| format!("\"{}\"", json_esc(e))).collect();
            let extra = format!(
                "\"entrada\": \"{}\", \"arquivos\": [{}], \"n_arquivos\": {}",
                json_esc(entrada), arqs_json.join(", "), arquivos.len()
            );
            emitir_final("unzip", blob.len(), total_out, &out_dir.to_string_lossy(), 0.0, mib_s,
                         tempo_ms, &format!("nativo_cpu_core_{}", core.versao()), &txt, args.json, &extra);
            Ok(())
        }
        _ => Err("comando desconhecido".to_string()),
    }
}

fn main() -> ExitCode {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let mut json_flag = argv.iter().any(|a| a == "--json");
    let args = match parse_args(&argv) {
        Ok(a) => { json_flag = a.json; a }
        Err(e) if e == "__version__" => {
            match Core::carregar() {
                Ok(c) => {
                    println!("gpurar-native 0.2.0 (core {})", c.versao());
                    return ExitCode::SUCCESS;
                }
                Err(_) => {
                    println!("gpurar-native 0.2.0");
                    return ExitCode::SUCCESS;
                }
            }
        }
        Err(e) if e.is_empty() => {
            print!("{}", ajuda());
            return ExitCode::SUCCESS;
        }
        Err(e) => {
            if json_flag { println!("{{\"ok\": false, \"erro\": \"{}\"}}", json_esc(&e)); }
            else { eprintln!("erro: {e}"); }
            return ExitCode::from(1);
        }
    };
    let core = match Core::carregar() {
        Ok(c) => c,
        Err(e) => {
            if json_flag { println!("{{\"ok\": false, \"erro\": \"{}\"}}", json_esc(&e)); }
            else { eprintln!("erro: {e}"); }
            return ExitCode::from(1);
        }
    };
    match rodar(&args, &core) {
        Ok(_) => ExitCode::SUCCESS,
        Err(e) => {
            if json_flag { println!("{{\"ok\": false, \"erro\": \"{}\"}}", json_esc(&e)); }
            else { eprintln!("erro: {e}"); }
            ExitCode::from(1)
        }
    }
}
