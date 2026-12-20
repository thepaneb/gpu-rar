// CLI nativa leve do gpu-rar para o formato .gpurar (alg 1/2).
//
// Não depende de Python nem de torch: carrega native/gpurar_core.dll (C++
// puro, CPU) via LoadLibraryA/GetProcAddress e chama a API C. Startup de
// poucos milissegundos e binário de ~poucas centenas de KB.

use std::ffi::{c_char, c_void, CStr, CString};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

#[link(name = "kernel32")]
extern "system" {
    fn LoadLibraryA(nome: *const c_char) -> *mut c_void;
    fn GetProcAddress(modulo: *mut c_void, nome: *const c_char) -> *mut c_void;
    fn GetModuleFileNameA(modulo: *mut c_void, buf: *mut c_char, tam: u32) -> u32;
}

type FnComp = unsafe extern "C" fn(
    *const u8,
    u64,
    u64,
    i32,
    *mut *mut u8,
    *mut u64,
) -> i32;
type FnDecomp = unsafe extern "C" fn(*const u8, u64, *mut *mut u8, *mut u64) -> i32;
type FnFree = unsafe extern "C" fn(*mut u8);
type FnErro = unsafe extern "C" fn() -> *const c_char;
type FnVer = unsafe extern "C" fn() -> *const c_char;

struct Core {
    comp: FnComp,
    decomp: FnDecomp,
    free: FnFree,
    erro: FnErro,
    ver: FnVer,
}

fn exe_dir() -> PathBuf {
    let mut buf = [0i8; 1024];
    unsafe {
        let n = GetModuleFileNameA(std::ptr::null_mut(), buf.as_mut_ptr(), buf.len() as u32);
        if n > 0 {
            let s = CStr::from_ptr(buf.as_ptr()).to_string_lossy().to_string();
            if let Some(p) = Path::new(&s).parent() {
                return p.to_path_buf();
            }
        }
    }
    PathBuf::from(".")
}

fn candidatos_dll() -> Vec<String> {
    let mut v = Vec::new();
    if let Ok(p) = std::env::var("GPURAR_CORE_DLL") {
        v.push(p);
    }
    let dir = exe_dir();
    v.push(dir.join("gpurar_core.dll").to_string_lossy().to_string());
    // exe em native/ -> mesma pasta; exe em native/cli_rust/target/release -> ../../../gpurar_core.dll
    for anc in [2usize, 3usize] {
        let mut p = dir.clone();
        for _ in 0..anc {
            if let Some(par) = p.parent() {
                p = par.to_path_buf();
            }
        }
        v.push(p.join("gpurar_core.dll").to_string_lossy().to_string());
    }
    v.push("native/gpurar_core.dll".to_string());
    v.push("gpurar_core.dll".to_string());
    v
}

unsafe fn resolve(modulo: *mut c_void, nome: &str) -> Result<*mut c_void, String> {
    let c = CString::new(nome).unwrap();
    let p = GetProcAddress(modulo, c.as_ptr());
    if p.is_null() {
        Err(format!("símbolo {nome} não encontrado em gpurar_core.dll"))
    } else {
        Ok(p)
    }
}

impl Core {
    fn carregar() -> Result<Core, String> {
        let mut ultimo_erro = String::new();
        let mut modulo: *mut c_void = std::ptr::null_mut();
        for cand in candidatos_dll() {
            let c = CString::new(cand.as_str()).map_err(|_| "caminho inválido".to_string())?;
            let m = unsafe { LoadLibraryA(c.as_ptr()) };
            if !m.is_null() {
                modulo = m;
                break;
            }
            ultimo_erro = cand;
        }
        if modulo.is_null() {
            return Err(format!(
                "não foi possível carregar gpurar_core.dll (tentado: {ultimo_erro}); rode tools/build_gpurar_core.ps1 ou defina GPURAR_CORE_DLL"
            ));
        }
        unsafe {
            let comp: FnComp = std::mem::transmute(resolve(modulo, "gpurar_core_gpurar_compress")?);
            let decomp: FnDecomp =
                std::mem::transmute(resolve(modulo, "gpurar_core_gpurar_decompress")?);
            let free: FnFree = std::mem::transmute(resolve(modulo, "gpurar_core_free")?);
            let erro: FnErro = std::mem::transmute(resolve(modulo, "gpurar_core_ultimo_erro")?);
            let ver: FnVer = std::mem::transmute(resolve(modulo, "gpurar_core_versao")?);
            Ok(Core { comp, decomp, free, erro, ver })
        }
    }

    fn ultimo_erro(&self) -> String {
        unsafe {
            let p = (self.erro)();
            if p.is_null() {
                "erro desconhecido".to_string()
            } else {
                CStr::from_ptr(p).to_string_lossy().to_string()
            }
        }
    }

    fn versao(&self) -> String {
        unsafe {
            let p = (self.ver)();
            if p.is_null() { "?".to_string() } else { CStr::from_ptr(p).to_string_lossy().to_string() }
        }
    }

    fn comprimir(&self, dados: &[u8], chunk: u64, alg: i32) -> Result<Vec<u8>, String> {
        let mut ptr: *mut u8 = std::ptr::null_mut();
        let mut len: u64 = 0;
        let rc = unsafe {
            (self.comp)(dados.as_ptr(), dados.len() as u64, chunk, alg, &mut ptr, &mut len)
        };
        if rc != 0 {
            return Err(self.ultimo_erro());
        }
        let saida = unsafe { std::slice::from_raw_parts(ptr, len as usize).to_vec() };
        unsafe { (self.free)(ptr) };
        Ok(saida)
    }

    fn descomprimir(&self, dados: &[u8]) -> Result<Vec<u8>, String> {
        let mut ptr: *mut u8 = std::ptr::null_mut();
        let mut len: u64 = 0;
        let rc = unsafe { (self.decomp)(dados.as_ptr(), dados.len() as u64, &mut ptr, &mut len) };
        if rc != 0 {
            return Err(self.ultimo_erro());
        }
        let saida = unsafe { std::slice::from_raw_parts(ptr, len as usize).to_vec() };
        unsafe { (self.free)(ptr) };
        Ok(saida)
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
    "gpurar-native — CLI nativa leve do gpu-rar (.gpurar, sem Python/torch)

Uso:
  gpurar-native --version | --help
  gpurar-native compress <entrada> [-o saida] [--chunk-mib N] [--algoritmo 1|2] [--json]
  gpurar-native decompress <entrada> [-o saida] [--json]

Comandos:
  compress    comprime um arquivo para .gpurar (alg 2 = bwt+mtf+rle+huf, padrão)
  decompress  descomprime um .gpurar (v1/v2)

Opções:
  -o, --saida <arquivo>   arquivo de saída (default: entrada + .gpurar / sem .gpurar)
  --chunk-mib <N>         tamanho do chunk em MiB (default 1.0)
  --algoritmo <1|2>       algoritmo do .gpurar (default 2)
  --json                  imprime uma linha JSON com o resultado
  GPURAR_CORE_DLL         caminho alternativo para gpurar_core.dll
"
}

struct Args {
    comando: String,
    entrada: String,
    saida: Option<String>,
    chunk_mib: f64,
    algoritmo: i32,
    json: bool,
}

fn parse_args(argv: &[String]) -> Result<Args, String> {
    if argv.is_empty() || argv.iter().any(|a| a == "-h" || a == "--help") {
        return Err(String::new());
    }
    if argv.iter().any(|a| a == "--version" || a == "-V") {
        return Err("__version__".to_string());
    }
    let comando = argv[0].clone();
    if comando != "compress" && comando != "decompress" {
        return Err(format!("comando desconhecido: {comando} (use --help)"));
    }
    let mut pos: Vec<String> = Vec::new();
    let mut saida = None;
    let mut chunk_mib = 1.0f64;
    let mut algoritmo = 2i32;
    let mut json = false;
    let mut i = 1;
    while i < argv.len() {
        match argv[i].as_str() {
            "-o" | "--saida" => {
                i += 1;
                if i >= argv.len() {
                    return Err("faltou valor para -o/--saida".to_string());
                }
                saida = Some(argv[i].clone());
            }
            "--chunk-mib" => {
                i += 1;
                if i >= argv.len() {
                    return Err("faltou valor para --chunk-mib".to_string());
                }
                chunk_mib = argv[i].parse().map_err(|_| "chunk-mib inválido".to_string())?;
            }
            "--algoritmo" => {
                i += 1;
                if i >= argv.len() {
                    return Err("faltou valor para --algoritmo".to_string());
                }
                algoritmo = argv[i].parse().map_err(|_| "algoritmo inválido".to_string())?;
            }
            "--json" => json = true,
            a if a.starts_with('-') => return Err(format!("opção desconhecida: {a}")),
            a => pos.push(a.to_string()),
        }
        i += 1;
    }
    if pos.len() != 1 {
        return Err("informe exatamente um arquivo de entrada".to_string());
    }
    if algoritmo != 1 && algoritmo != 2 {
        return Err("algoritmo deve ser 1 ou 2".to_string());
    }
    if !(chunk_mib > 0.0) {
        return Err("chunk-mib deve ser > 0".to_string());
    }
    Ok(Args { comando, entrada: pos.remove(0), saida, chunk_mib, algoritmo, json })
}

fn rodar(args: &Args) -> Result<String, String> {
    let core = Core::carregar()?;
    let entrada = PathBuf::from(&args.entrada);
    let dados = fs::read(&entrada).map_err(|e| format!("erro lendo {}: {e}", entrada.display()))?;
    let chunk = ((args.chunk_mib * (1024.0 * 1024.0)) as u64).max(1);
    let t0 = Instant::now();
    let (saida_bytes, saida_path, comp_bytes) = if args.comando == "compress" {
        let comp = core.comprimir(&dados, chunk, args.algoritmo)?;
        let saida = match &args.saida {
            Some(s) => PathBuf::from(s),
            None => PathBuf::from(format!("{}.gpurar", args.entrada)),
        };
        (comp, saida, true)
    } else {
        let dec = core.descomprimir(&dados)?;
        let saida = match &args.saida {
            Some(s) => PathBuf::from(s),
            None => {
                if entrada.extension().and_then(|e| e.to_str()) == Some("gpurar") {
                    entrada.with_extension("")
                } else {
                    PathBuf::from(format!("{}.out", args.entrada))
                }
            }
        };
        (dec, saida, false)
    };
    let dt = t0.elapsed().as_secs_f64();
    fs::write(&saida_path, &saida_bytes)
        .map_err(|e| format!("erro escrevendo {}: {e}", saida_path.display()))?;
    let in_len = dados.len() as f64;
    let out_len = saida_bytes.len() as f64;
    let (razao, mib_s) = if comp_bytes {
        (if out_len > 0.0 { in_len / out_len } else { 0.0 }, if dt > 0.0 { in_len / (1 << 20) as f64 / dt } else { 0.0 })
    } else {
        (if in_len > 0.0 { out_len / in_len } else { 0.0 }, if dt > 0.0 { out_len / (1 << 20) as f64 / dt } else { 0.0 })
    };
    let tempo_ms = dt * 1000.0;
    let txt = if comp_bytes {
        format!(
            "{} -> {}: {} -> {} bytes (razão {:.2}x, {:.1} MiB/s, {:.1} ms, alg {}, nativo CPU, core {})",
            args.entrada, saida_path.display(), dados.len(), saida_bytes.len(), razao, mib_s, tempo_ms, args.algoritmo, core.versao()
        )
    } else {
        format!(
            "{} -> {}: {} -> {} bytes ({:.1} MiB/s, {:.1} ms, nativo CPU, core {})",
            args.entrada, saida_path.display(), dados.len(), saida_bytes.len(), mib_s, tempo_ms, core.versao()
        )
    };
    if args.json {
        let json = format!(
            "{{\"ok\": true, \"comando\": \"{}\", \"formato\": \"gpurar\", \"entrada\": \"{}\", \"saida\": \"{}\", \"entrada_bytes\": {}, \"saida_bytes\": {}, \"razao\": {:.4}, \"tempo_ms\": {:.2}, \"mib_s\": {:.2}, \"algoritmo\": {}, \"chunk_mib\": {}, \"motor\": \"nativo_cpu_core_{}\"}}",
            args.comando,
            json_esc(&args.entrada),
            json_esc(&saida_path.to_string_lossy()),
            dados.len(),
            saida_bytes.len(),
            razao,
            tempo_ms,
            mib_s,
            args.algoritmo,
            args.chunk_mib,
            json_esc(&core.versao()),
        );
        println!("{json}");
        Ok(String::new())
    } else {
        println!("{txt}");
        Ok(String::new())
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
            if json_flag {
                println!("{{\"ok\": false, \"erro\": \"{}\"}}", json_esc(&e));
            } else {
                eprintln!("erro: {e}");
            }
            return ExitCode::from(1);
        }
    };
    match rodar(&args) {
        Ok(_) => ExitCode::SUCCESS,
        Err(e) => {
            if json_flag {
                println!("{{\"ok\": false, \"erro\": \"{}\"}}", json_esc(&e));
            } else {
                eprintln!("erro: {e}");
            }
            ExitCode::from(1)
        }
    }
}
