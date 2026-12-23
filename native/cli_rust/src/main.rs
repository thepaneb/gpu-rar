// CLI nativa leve do gpu-rar: .gpurar, Deflate e ZIP sem Python/torch.
//
// Carrega a biblioteca nativa do núcleo (gpurar_core.dll/.so/.dylib, C++ puro
// CPU) e, opcionalmente, a do CUDA (gpurar_cuda.dll/.so/.dylib, alg1/alg2 em
// GPU) via LoadLibraryA/GetProcAddress no Windows ou dlopen/dlsym no Unix, e
// chama a API C (gpurar_compress/decompress, deflate_compress/decompress,
// crc32). ZIP é escrito/lido em Rust usando o Deflate do core.

use std::ffi::{c_char, c_void, CStr, CString};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::{Mutex, OnceLock};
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

type FnProgressoCb = unsafe extern "C" fn(u64, u64, *mut c_void);
type FnCompExProg = unsafe extern "C" fn(
    *const u8, u64, u64, i32, i32, i32, Option<FnProgressoCb>, *mut c_void, *mut *mut u8,
    *mut u64,
) -> i32;
type FnCodecTotal = unsafe extern "C" fn() -> i32;
type FnCodecInfo = unsafe extern "C" fn(i32, *mut CodecInfo) -> i32;
type FnCodecIdPorNome = unsafe extern "C" fn(*const c_char) -> i32;
type FnCodecComp = unsafe extern "C" fn(
    i32, *const u8, u64, i32, i32, Option<FnProgressoCb>, *mut c_void, *mut *mut u8, *mut u64,
) -> i32;
type FnCodecDecomp = unsafe extern "C" fn(
    i32, *const u8, u64, u64, Option<FnProgressoCb>, *mut c_void, *mut *mut u8, *mut u64,
) -> i32;
type FnFrameComp = unsafe extern "C" fn(
    i32, *const u8, u64, i32, Option<FnProgressoCb>, *mut c_void, *mut *mut u8, *mut u64,
) -> i32;
type FnFrameDecomp = unsafe extern "C" fn(
    i32, *const u8, u64, u64, Option<FnProgressoCb>, *mut c_void, *mut *mut u8, *mut u64,
) -> i32;
type FnContainerDetectar = unsafe extern "C" fn(*const u8, u64) -> i32;
type FnContainerIdPorNome = unsafe extern "C" fn(*const c_char) -> i32;
type FnContainerNome = unsafe extern "C" fn(i32) -> *const c_char;
type FnContainerComp = unsafe extern "C" fn(
    i32, *const u8, u64, i32, Option<FnProgressoCb>, *mut c_void, *mut *mut u8, *mut u64,
) -> i32;
type FnContainerDecomp = unsafe extern "C" fn(
    i32, *const u8, u64, u64, Option<FnProgressoCb>, *mut c_void, *mut *mut u8, *mut u64,
) -> i32;

#[repr(C)]
struct CodecInfo {
    id: i32,
    nome: [u8; 24],
    descricao: [u8; 96],
    licenca: [u8; 32],
    faixa: i32,
    implementado: i32,
    gpu: i32,
    nivel_min: i32,
    nivel_max: i32,
    filtros: i32,
}

fn campo_cstr(buf: &[u8]) -> String {
    let fim = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..fim]).to_string()
}

fn codec_info_vazia() -> CodecInfo {
    unsafe { std::mem::zeroed() }
}
type FnDecompLimitProg = unsafe extern "C" fn(
    *const u8, u64, u64, Option<FnProgressoCb>, *mut c_void, *mut *mut u8, *mut u64,
) -> i32;
type FnDefCompExProg = unsafe extern "C" fn(
    *const u8, u64, u64, i32, i32, i32, i32, Option<FnProgressoCb>, *mut c_void,
    *mut *mut u8, *mut u64,
) -> i32;
type FnDefDecompLimitProg = unsafe extern "C" fn(
    *const u8, u64, u64, Option<FnProgressoCb>, *mut c_void, *mut *mut u8, *mut u64,
) -> i32;
type FnInflateBatch = unsafe extern "C" fn(
    *const u8, *const u32, *const u32, *mut u8, *const u32, *const u32, *mut i32, i32,
) -> i32;
type Fn7zExtrair = unsafe extern "C" fn(*const c_char, *const c_char, u64) -> i32;
type FnCrc = unsafe extern "C" fn(*const u8, u64) -> u32;
type FnFree = unsafe extern "C" fn(*mut u8);
type FnErro = unsafe extern "C" fn() -> *const c_char;
type FnVer = unsafe extern "C" fn() -> *const c_char;

struct Core {
    comp_ex: FnCompExProg,
    decomp: FnDecompLimitProg,
    def_comp: FnDefCompExProg,
    def_decomp: FnDefDecompLimitProg,
    codec_total: FnCodecTotal,
    codec_info_indice: FnCodecInfo,
    codec_info_id: FnCodecInfo,
    codec_id_por_nome: FnCodecIdPorNome,
    codec_comp: FnCodecComp,
    codec_decomp: FnCodecDecomp,
    frame_comp: FnFrameComp,
    frame_decomp: FnFrameDecomp,
    cont_detectar: FnContainerDetectar,
    cont_id_por_nome: FnContainerIdPorNome,
    cont_nome: FnContainerNome,
    cont_comp: FnContainerComp,
    cont_decomp: FnContainerDecomp,
    crc: FnCrc,
    free: FnFree,
    erro: FnErro,
    ver: FnVer,
    sete_z: Option<Fn7zExtrair>,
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

/// Como `resolve`, mas retorna None quando o símbolo não existe (compat com DLLs antigas).
unsafe fn resolve_opcional(modulo: *mut c_void, nome: &str) -> Option<*mut c_void> {
    let c = CString::new(nome).ok()?;
    #[cfg(windows)]
    let p = GetProcAddress(modulo, c.as_ptr());
    #[cfg(unix)]
    let p = dlsym(modulo, c.as_ptr());
    #[cfg(not(any(windows, unix)))]
    let p = std::ptr::null_mut();
    if p.is_null() { None } else { Some(p) }
}

type FnDisponivel = unsafe extern "C" fn() -> i32;

/// Motor CUDA opcional (gpurar_cuda.dll): acelera .gpurar alg1/alg2.
struct CudaMotor {
    comp_ex: FnCompExProg,
    decomp: FnDecompLimitProg,
    def_comp: FnDefCompExProg,
    inflate_batch: FnInflateBatch,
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
                    let comp_ex: FnCompExProg = std::mem::transmute(resolve(
                        m, "gpurar_cuda_gpurar_compress_ex_progresso", dll)?);
                    let decomp: FnDecompLimitProg = std::mem::transmute(resolve(
                        m,
                        "gpurar_cuda_gpurar_decompress_limit_progresso",
                        dll,
                    )?);
                    let def_comp: FnDefCompExProg = std::mem::transmute(resolve(
                        m,
                        "gpurar_cuda_deflate_compress_gpu_progresso",
                        dll,
                    )?);
                    let inflate_batch: FnInflateBatch =
                        std::mem::transmute(resolve(m, "gpurar_inflate_batch", dll)?);
                    let free: FnFree = std::mem::transmute(resolve(m, "gpurar_cuda_free", dll)?);
                    let erro: FnErro =
                        std::mem::transmute(resolve(m, "gpurar_cuda_ultimo_erro", dll)?);
                    let ver: FnVer = std::mem::transmute(resolve(m, "gpurar_cuda_versao", dll)?);
                    let disponivel: FnDisponivel =
                        std::mem::transmute(resolve(m, "gpurar_cuda_disponivel", dll)?);
                    Ok(CudaMotor {
                        comp_ex,
                        decomp,
                        def_comp,
                        inflate_batch,
                        free,
                        erro,
                        ver,
                        disponivel,
                    })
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

    fn comprimir_ex(&self, dados: &[u8], chunk: u64, alg: i32, nivel: i32, filtro: i32,
                    progresso: bool) -> Result<Vec<u8>, String> {
        let mut ptr: *mut u8 = std::ptr::null_mut();
        let mut len: u64 = 0;
        let cb = if progresso { Some(progresso_cb as FnProgressoCb) } else { None };
        let rc = unsafe {
            (self.comp_ex)(dados.as_ptr(), dados.len() as u64, chunk, alg, nivel, filtro, cb,
                           std::ptr::null_mut(), &mut ptr, &mut len)
        };
        if rc != 0 { return Err(self.ultimo_erro()); }
        Ok(self.pegar(ptr, len))
    }

    fn descomprimir(&self, dados: &[u8], limite: u64, progresso: bool) -> Result<Vec<u8>, String> {
        let mut ptr: *mut u8 = std::ptr::null_mut();
        let mut len: u64 = 0;
        let cb = if progresso { Some(progresso_cb as FnProgressoCb) } else { None };
        let rc = unsafe {
            (self.decomp)(dados.as_ptr(), dados.len() as u64, limite, cb, std::ptr::null_mut(), &mut ptr, &mut len)
        };
        if rc != 0 { return Err(self.ultimo_erro()); }
        Ok(self.pegar(ptr, len))
    }

    fn deflate_compress(&self, dados: &[u8], chunk: u64, parsing: i32, podar: i32,
                         iteracoes: i32, workers: i32, progresso: bool) -> Result<Vec<u8>, String> {
        let mut ptr: *mut u8 = std::ptr::null_mut();
        let mut len: u64 = 0;
        let cb = if progresso { Some(progresso_cb as FnProgressoCb) } else { None };
        let rc = unsafe {
            (self.def_comp)(dados.as_ptr(), dados.len() as u64, chunk, parsing, podar,
                            iteracoes, workers, cb, std::ptr::null_mut(), &mut ptr, &mut len)
        };
        if rc != 0 { return Err(self.ultimo_erro()); }
        Ok(self.pegar(ptr, len))
    }

    fn inflate_batch(&self, blob: &[u8], coff: &[u32], clen: &[u32], out: &mut [u8],
                     ooff: &[u32], ocap: &[u32], written: &mut [i32]) -> Result<(), String> {
        let rc = unsafe {
            (self.inflate_batch)(blob.as_ptr(), coff.as_ptr(), clen.as_ptr(), out.as_mut_ptr(),
                                 ooff.as_ptr(), ocap.as_ptr(), written.as_mut_ptr(),
                                 coff.len() as i32)
        };
        if rc != 0 { return Err(self.ultimo_erro()); }
        Ok(())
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
            let comp_ex: FnCompExProg = std::mem::transmute(resolve(
                modulo, "gpurar_core_gpurar_compress_ex_progresso", dll)?);
            let decomp: FnDecompLimitProg = std::mem::transmute(resolve(
                modulo,
                "gpurar_core_gpurar_decompress_limit_progresso",
                dll,
            )?);
            let def_comp: FnDefCompExProg = std::mem::transmute(resolve(
                modulo, "gpurar_core_deflate_compress_ex_progresso", dll)?);
            let def_decomp: FnDefDecompLimitProg = std::mem::transmute(resolve(
                modulo,
                "gpurar_core_deflate_decompress_limit_progresso",
                dll,
            )?);
            let codec_total: FnCodecTotal =
                std::mem::transmute(resolve(modulo, "gpurar_core_codec_total", dll)?);
            let codec_info_indice: FnCodecInfo = std::mem::transmute(resolve(
                modulo, "gpurar_core_codec_info_por_indice", dll)?);
            let codec_info_id: FnCodecInfo = std::mem::transmute(resolve(
                modulo, "gpurar_core_codec_info_por_id", dll)?);
            let codec_id_por_nome: FnCodecIdPorNome = std::mem::transmute(resolve(
                modulo, "gpurar_core_codec_id_por_nome", dll)?);
            let codec_comp: FnCodecComp = std::mem::transmute(resolve(
                modulo, "gpurar_core_codec_comprimir", dll)?);
            let codec_decomp: FnCodecDecomp = std::mem::transmute(resolve(
                modulo, "gpurar_core_codec_descomprimir", dll)?);
            let frame_comp: FnFrameComp = std::mem::transmute(resolve(
                modulo, "gpurar_core_codec_frame_comprimir", dll)?);
            let frame_decomp: FnFrameDecomp = std::mem::transmute(resolve(
                modulo, "gpurar_core_codec_frame_descomprimir", dll)?);
            let cont_detectar: FnContainerDetectar = std::mem::transmute(resolve(
                modulo, "gpurar_core_container_detectar", dll)?);
            let cont_id_por_nome: FnContainerIdPorNome = std::mem::transmute(resolve(
                modulo, "gpurar_core_container_id_por_nome", dll)?);
            let cont_nome: FnContainerNome = std::mem::transmute(resolve(
                modulo, "gpurar_core_container_nome", dll)?);
            let cont_comp: FnContainerComp = std::mem::transmute(resolve(
                modulo, "gpurar_core_container_comprimir", dll)?);
            let cont_decomp: FnContainerDecomp = std::mem::transmute(resolve(
                modulo, "gpurar_core_container_descomprimir", dll)?);
            let crc: FnCrc = std::mem::transmute(resolve(modulo, "gpurar_core_crc32", dll)?);
            let free: FnFree = std::mem::transmute(resolve(modulo, "gpurar_core_free", dll)?);
            let erro: FnErro = std::mem::transmute(resolve(modulo, "gpurar_core_ultimo_erro", dll)?);
            let ver: FnVer = std::mem::transmute(resolve(modulo, "gpurar_core_versao", dll)?);
            let sete_z: Option<Fn7zExtrair> = resolve_opcional(modulo, "gpurar_core_7z_extrair")
                .map(|p| std::mem::transmute(p));
            Ok(Core { comp_ex, decomp, def_comp, def_decomp, codec_total,
                      codec_info_indice, codec_info_id, codec_id_por_nome,
                      codec_comp, codec_decomp, frame_comp, frame_decomp,
                      cont_detectar, cont_id_por_nome, cont_nome, cont_comp, cont_decomp,
                      crc, free, erro, ver, sete_z })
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

    fn comprimir_ex(&self, dados: &[u8], chunk: u64, alg: i32, nivel: i32, filtro: i32,
                    progresso: bool) -> Result<Vec<u8>, String> {
        let mut ptr: *mut u8 = std::ptr::null_mut();
        let mut len: u64 = 0;
        let cb = if progresso { Some(progresso_cb as FnProgressoCb) } else { None };
        let rc = unsafe {
            (self.comp_ex)(dados.as_ptr(), dados.len() as u64, chunk, alg, nivel, filtro, cb,
                           std::ptr::null_mut(), &mut ptr, &mut len)
        };
        if rc != 0 { return Err(self.ultimo_erro()); }
        Ok(self.pegar(ptr, len))
    }

    fn descomprimir(&self, dados: &[u8], limite: u64, progresso: bool) -> Result<Vec<u8>, String> {
        let mut ptr: *mut u8 = std::ptr::null_mut();
        let mut len: u64 = 0;
        let cb = if progresso { Some(progresso_cb as FnProgressoCb) } else { None };
        let rc = unsafe {
            (self.decomp)(dados.as_ptr(), dados.len() as u64, limite, cb, std::ptr::null_mut(), &mut ptr, &mut len)
        };
        if rc != 0 { return Err(self.ultimo_erro()); }
        Ok(self.pegar(ptr, len))
    }

    fn deflate_compress(&self, dados: &[u8], chunk: u64, parsing: i32, podar: i32,
                         iteracoes: i32, workers: i32, progresso: bool) -> Result<Vec<u8>, String> {
        let mut ptr: *mut u8 = std::ptr::null_mut();
        let mut len: u64 = 0;
        let cb = if progresso { Some(progresso_cb as FnProgressoCb) } else { None };
        let rc = unsafe {
            (self.def_comp)(dados.as_ptr(), dados.len() as u64, chunk, parsing, podar,
                            iteracoes, workers, cb, std::ptr::null_mut(), &mut ptr, &mut len)
        };
        if rc != 0 { return Err(self.ultimo_erro()); }
        Ok(self.pegar(ptr, len))
    }

    fn deflate_decompress(&self, dados: &[u8], limite: u64, progresso: bool) -> Result<Vec<u8>, String> {
        let mut ptr: *mut u8 = std::ptr::null_mut();
        let mut len: u64 = 0;
        let cb = if progresso { Some(progresso_cb as FnProgressoCb) } else { None };
        let rc = unsafe {
            (self.def_decomp)(dados.as_ptr(), dados.len() as u64, limite, cb, std::ptr::null_mut(), &mut ptr, &mut len)
        };
        if rc != 0 { return Err(self.ultimo_erro()); }
        Ok(self.pegar(ptr, len))
    }

    fn codec_comprimir(&self, id: i32, dados: &[u8], nivel: i32, filtro: i32,
                       progresso: bool) -> Result<Vec<u8>, String> {
        let mut ptr: *mut u8 = std::ptr::null_mut();
        let mut len: u64 = 0;
        let cb = if progresso { Some(progresso_cb as FnProgressoCb) } else { None };
        let rc = unsafe {
            (self.codec_comp)(id, dados.as_ptr(), dados.len() as u64, nivel, filtro, cb,
                              std::ptr::null_mut(), &mut ptr, &mut len)
        };
        if rc != 0 { return Err(self.ultimo_erro()); }
        Ok(self.pegar(ptr, len))
    }

    fn codec_descomprimir(&self, id: i32, dados: &[u8], limite: u64,
                          progresso: bool) -> Result<Vec<u8>, String> {
        let mut ptr: *mut u8 = std::ptr::null_mut();
        let mut len: u64 = 0;
        let cb = if progresso { Some(progresso_cb as FnProgressoCb) } else { None };
        let rc = unsafe {
            (self.codec_decomp)(id, dados.as_ptr(), dados.len() as u64, limite, cb,
                                std::ptr::null_mut(), &mut ptr, &mut len)
        };
        if rc != 0 { return Err(self.ultimo_erro()); }
        Ok(self.pegar(ptr, len))
    }

    fn codec_frame_comprimir(&self, id: i32, dados: &[u8], nivel: i32,
                             progresso: bool) -> Result<Vec<u8>, String> {
        let mut ptr: *mut u8 = std::ptr::null_mut();
        let mut len: u64 = 0;
        let cb = if progresso { Some(progresso_cb as FnProgressoCb) } else { None };
        let rc = unsafe {
            (self.frame_comp)(id, dados.as_ptr(), dados.len() as u64, nivel, cb,
                              std::ptr::null_mut(), &mut ptr, &mut len)
        };
        if rc != 0 { return Err(self.ultimo_erro()); }
        Ok(self.pegar(ptr, len))
    }

    fn codec_frame_descomprimir(&self, id: i32, dados: &[u8], limite: u64,
                                progresso: bool) -> Result<Vec<u8>, String> {
        let mut ptr: *mut u8 = std::ptr::null_mut();
        let mut len: u64 = 0;
        let cb = if progresso { Some(progresso_cb as FnProgressoCb) } else { None };
        let rc = unsafe {
            (self.frame_decomp)(id, dados.as_ptr(), dados.len() as u64, limite, cb,
                                std::ptr::null_mut(), &mut ptr, &mut len)
        };
        if rc != 0 { return Err(self.ultimo_erro()); }
        Ok(self.pegar(ptr, len))
    }

    fn container_detectar(&self, dados: &[u8]) -> i32 {
        unsafe { (self.cont_detectar)(dados.as_ptr(), dados.len() as u64) }
    }

    fn container_id_por_nome(&self, nome: &str) -> i32 {
        let c = match CString::new(nome) { Ok(c) => c, Err(_) => return -1 };
        unsafe { (self.cont_id_por_nome)(c.as_ptr()) }
    }

    fn container_nome(&self, id: i32) -> String {
        unsafe {
            let p = (self.cont_nome)(id);
            if p.is_null() { "?".to_string() } else { CStr::from_ptr(p).to_string_lossy().to_string() }
        }
    }

    fn container_comprimir(&self, id: i32, dados: &[u8], nivel: i32,
                           progresso: bool) -> Result<Vec<u8>, String> {
        let mut ptr: *mut u8 = std::ptr::null_mut();
        let mut len: u64 = 0;
        let cb = if progresso { Some(progresso_cb as FnProgressoCb) } else { None };
        let rc = unsafe {
            (self.cont_comp)(id, dados.as_ptr(), dados.len() as u64, nivel, cb,
                             std::ptr::null_mut(), &mut ptr, &mut len)
        };
        if rc != 0 { return Err(self.ultimo_erro()); }
        Ok(self.pegar(ptr, len))
    }

    fn container_descomprimir(&self, id: i32, dados: &[u8], limite: u64,
                              progresso: bool) -> Result<Vec<u8>, String> {
        let mut ptr: *mut u8 = std::ptr::null_mut();
        let mut len: u64 = 0;
        let cb = if progresso { Some(progresso_cb as FnProgressoCb) } else { None };
        let rc = unsafe {
            (self.cont_decomp)(id, dados.as_ptr(), dados.len() as u64, limite, cb,
                               std::ptr::null_mut(), &mut ptr, &mut len)
        };
        if rc != 0 { return Err(self.ultimo_erro()); }
        Ok(self.pegar(ptr, len))
    }

    fn crc32(&self, dados: &[u8]) -> u32 {
        unsafe { (self.crc)(dados.as_ptr(), dados.len() as u64) }
    }
}

static PROGRESSO_CMD: OnceLock<Mutex<String>> = OnceLock::new();

fn emitir_progresso_json(comando: &str, feito: u64, total: u64) {
    let pct = if total > 0 {
        ((feito as u128 * 100) / total as u128).min(100) as u64
    } else {
        0
    };
    let mut err = std::io::stderr();
    let _ = writeln!(
        err,
        "{{\"evento\":\"progresso\",\"comando\":\"{}\",\"feito\":{},\"total\":{},\"pct\":{}}}",
        json_esc(comando),
        feito,
        total,
        pct
    );
    let _ = err.flush();
}

extern "C" fn progresso_cb(feito: u64, total: u64, _user: *mut c_void) {
    let cmd = PROGRESSO_CMD
        .get()
        .and_then(|m| m.lock().ok().map(|g| g.clone()))
        .unwrap_or_default();
    emitir_progresso_json(&cmd, feito, total);
}

fn definir_comando_progresso(comando: &str) {
    let m = PROGRESSO_CMD.get_or_init(|| Mutex::new(String::new()));
    if let Ok(mut g) = m.lock() {
        *g = comando.to_string();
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
  gpurar-native compress <entrada> [-o saida] [--chunk-mib N] [--algoritmo nome|id] [--perfil rapido|equilibrado|maximo] [--nivel N] [--filtro none|delta|bcj|shuffle] [--motor auto|cpu|cuda] [--json]
  gpurar-native decompress <entrada> [-o saida] [--motor auto|cpu|cuda] [--json]
  gpurar-native codecs [--json]
  gpurar-native codec <compress|decompress> <entrada> -o saida --algoritmo <nome|id> [--frame] [--nivel N] [--filtro none|delta|bcj|shuffle] [--limite-mib N] [--json]
  gpurar-native deflate <entrada> [-o saida] [--chunk-mib N] [--parsing guloso|otimo] [--podar N] [--iteracoes N] [--workers N] [--motor auto|cpu|cuda] [--json]
  gpurar-native inflate <entrada> [-o saida] [--motor auto|cpu|cuda] [--limite-mib N] [--json]
  gpurar-native zip <arquivos...> [-o saida.zip] [--metodo auto|deflate|stored] [--chunk-mib N] [--parsing guloso|otimo] [--podar N] [--iteracoes N] [--workers N] [--motor auto|cpu|cuda] [--json]
  gpurar-native unzip <arquivo.zip> [-o pasta] [--motor auto|cpu|cuda] [--limite-mib N] [--json]
  gpurar-native uncab <arquivo.cab> [-o pasta] [--limite-mib N] [--json]
  gpurar-native un7z <arquivo.7z> [-o pasta] [--limite-mib N] [--json]
  gpurar-native container <compress|decompress> <entrada> [-o saida] [--formato auto|gzip|bz2|xz|lzma|zst|br|lz4|lzfse|z|zpaq|lzh] [--nivel N] [--limite-mib N] [--json]
  gpurar-native tar <arquivos...> [-o saida.tar[.gz|.bz2|.xz|.zst|.br|.lz4|.lzfse|.lzma]] [--formato auto|tar|gzip|bz2|xz|lzma|zst|br|lz4|lzfse] [--nivel N] [--json]
  gpurar-native untar <arquivo.tar[.gz|.bz2|.xz|.zst|.br|.lz4|.lzfse|.lzma]> [-o pasta] [--formato auto|tar|gzip|bz2|xz|lzma|zst|br|lz4|lzfse] [--limite-mib N] [--json]

Comandos:
  compress/decompress  formato .gpurar (alg 2 = bwt+mtf+rle+huf, padrão)
  deflate/inflate      Deflate cru (RFC 1951), compatível com zlib
  zip/unzip            contêiner ZIP com o Deflate nativo
  container            formatos standalone (.gz/.bz2/.xz/.lzma/.zst/.br/.lz4/.lzfse/.Z/.zpaq/.lzh)
  tar/untar            arquivos tar (ustar) com ou sem compressao (gzip/bzip2/xz/lzma/zstd/brotli/lz4/lzfse)
  codecs               lista o catálogo de codecs/IDs do .gpurar (disponíveis e planejados)

Opções:
  -o, --saida <caminho>  arquivo (ou pasta no unzip) de saída
  --chunk-mib <N>        tamanho do chunk em MiB (default 1.0)
  --algoritmo <nome|id>  codec do .gpurar (default 2/alg2; veja 'codecs';
                           ex.: 1, 2, rle, lzss, lzw, lzrw, lzp, huffman, deflate)
  --nivel <N>            nivel do codec (default 0; codecs da Onda 0 s� aceitam 0)
  --filtro <none|delta|bcj|shuffle>  filtro revers�vel antes do codec
                           (somente codecs novos; default none)
  --metodo <auto|deflate|stored>  método do zip (default auto)
  --parsing <guloso|otimo>  parsing do Deflate (default guloso)
  --podar <N>            DP ótimo: comprimentos por segmento (default 3; 0=exato)
  --iteracoes <N>        DP ótimo: iterações de Huffman (default 3)
  --workers <N>          threads por chunk no Deflate (default 0=auto até 8;
                           paraleliza parsing ótimo/CPU e o DP ótimo CUDA)
  --perfil <rapido|equilibrado|maximo>  perfil .gpurar: rapido=LZ4, equilibrado=Zstd, maximo=LZMA2
  --motor <auto|cpu|cuda>  motor de .gpurar/Deflate/ZIP (default auto: CUDA
                           em .gpurar >=1 MiB comp / >=256 KiB decomp,
                           deflate/zip >=16 MiB e unzip em lote >=8 MiB com
                           >=64 entradas pequenas; inflate stream única é CPU)
  --frame                (so com 'codec') usa frame padrao LZ4/Snappy em vez do payload interno
  --formato <nome|auto>  formato dos comandos container/tar/untar (default auto:
                           extensao no compress; magic/extensao no decompress)
  --progresso            emite eventos JSON de progresso no stderr
                           (compress/decompress/deflate/inflate/zip/unzip/container)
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
    algoritmo_nome: Option<String>,
    nivel: i32,
    filtro: i32,
    metodo: String,
    motor: String,
    parsing: String,
    podar: i32,
    iteracoes: i32,
    workers: i32,
    limite_mib: u64,
    frame: bool,
    formato: String,
    perfil: Option<String>,
    algoritmo_explicito: bool,
    nivel_explicito: bool,
    filtro_explicito: bool,
    progresso: bool,
    json: bool,
}

const LIMIAR_CUDA_COMP: u64 = 1 << 20;      // 1 MiB (.gpurar comprimindo)
const LIMIAR_CUDA_DECOMP: u64 = 256 << 10; // 256 KiB (.gpurar descomprimindo)
const LIMIAR_CUDA_DEFLATE: u64 = 16 << 20; // 16 MiB (deflate/zip)
const LIMIAR_CUDA_INFLATE: u64 = 8 << 20;  // 8 MiB (unzip em lote)
const LIMIAR_CUDA_LZ: u64 = 8 << 20;       // 8 MiB (codecs LZ Onda 1 em lote)

fn parse_args(argv: &[String]) -> Result<Args, String> {
    if argv.is_empty() || argv.iter().any(|a| a == "-h" || a == "--help") {
        return Err(String::new());
    }
    if argv.iter().any(|a| a == "--version" || a == "-V") {
        return Err("__version__".to_string());
    }
    let comando = argv[0].clone();
    if !matches!(comando.as_str(), "compress" | "decompress" | "deflate" | "inflate" | "zip" |
                 "unzip" | "uncab" | "un7z" | "codecs" | "codec" | "container" | "tar" | "untar") {
        return Err(format!("comando desconhecido: {comando} (use --help)"));
    }
    let mut pos: Vec<String> = Vec::new();
    let mut saida = None;
    let mut chunk_mib = 1.0f64;
    let mut algoritmo = 2i32;
    let mut algoritmo_nome: Option<String> = None;
    let mut nivel = 0i32;
    let mut filtro = 0i32;
    let mut metodo = "auto".to_string();
    let mut motor = "auto".to_string();
    let mut parsing = "guloso".to_string();
    let mut podar: i32 = 3;
    let mut iteracoes: i32 = 3;
    let mut workers: i32 = 0;
    let mut limite_mib: u64 = 1024;
    let mut frame = false;
    let mut formato = "auto".to_string();
    let mut perfil: Option<String> = None;
    let mut algoritmo_explicito = false;
    let mut nivel_explicito = false;
    let mut filtro_explicito = false;
    let mut progresso = false;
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
                algoritmo_explicito = true;
                match argv[i].parse::<i32>() {
                    Ok(n) => { algoritmo = n; algoritmo_nome = None; }
                    Err(_) => { algoritmo_nome = Some(argv[i].clone()); }
                }
            }
            "--nivel" => {
                i += 1;
                if i >= argv.len() { return Err("faltou valor para --nivel".to_string()); }
                nivel_explicito = true;
                nivel = argv[i].parse().map_err(|_| "nivel inválido".to_string())?;
                if nivel < 0 { return Err("nivel deve ser >= 0".to_string()); }
            }
            "--filtro" => {
                i += 1;
                if i >= argv.len() { return Err("faltou valor para --filtro".to_string()); }
                filtro_explicito = true;
                filtro = match argv[i].as_str() {
                    "none" | "nenhum" => 0,
                    "delta" => 1,
                    "bcj" | "bcj_x86" => 2,
                    "shuffle" | "shuffle4" => 3,
                    v => return Err(format!("filtro desconhecido: {v} (use none, delta, bcj ou shuffle)")),
                };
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
            "--parsing" => {
                i += 1;
                if i >= argv.len() { return Err("faltou valor para --parsing".to_string()); }
                parsing = argv[i].clone();
                if !matches!(parsing.as_str(), "guloso" | "otimo") {
                    return Err("parsing deve ser guloso ou otimo".to_string());
                }
            }
            "--podar" => {
                i += 1;
                if i >= argv.len() { return Err("faltou valor para --podar".to_string()); }
                podar = argv[i].parse().map_err(|_| "podar inválido".to_string())?;
            }
            "--iteracoes" => {
                i += 1;
                if i >= argv.len() { return Err("faltou valor para --iteracoes".to_string()); }
                iteracoes = argv[i].parse().map_err(|_| "iteracoes inválido".to_string())?;
            }
            "--workers" => {
                i += 1;
                if i >= argv.len() { return Err("faltou valor para --workers".to_string()); }
                workers = argv[i].parse().map_err(|_| "workers inválido".to_string())?;
            }
            "--limite-mib" => {
                i += 1;
                if i >= argv.len() { return Err("faltou valor para --limite-mib".to_string()); }
                limite_mib = argv[i].parse().map_err(|_| "limite-mib inválido".to_string())?;
                if limite_mib == 0 { return Err("limite-mib deve ser >= 1".to_string()); }
            }
            "--frame" => frame = true,
            "--formato" => {
                i += 1;
                if i >= argv.len() { return Err("faltou valor para --formato".to_string()); }
                formato = argv[i].clone();
                if formato.is_empty() { return Err("formato vazio".to_string()); }
            }
            "--perfil" => {
                i += 1;
                if i >= argv.len() { return Err("faltou valor para --perfil".to_string()); }
                let v = argv[i].as_str();
                if !matches!(v, "rapido" | "equilibrado" | "maximo") {
                    return Err("perfil deve ser rapido, equilibrado ou maximo".to_string());
                }
                perfil = Some(v.to_string());
            }
            "--progresso" => progresso = true,
            "--json" => json = true,
            a if a.starts_with('-') => return Err(format!("opção desconhecida: {a}")),
            a => pos.push(a.to_string()),
        }
        i += 1;
    }
    if comando == "codecs" {
        if !pos.is_empty() { return Err("codecs nao aceita arquivos de entrada".to_string()); }
    } else if comando == "codec" {
        if pos.len() != 2 || !matches!(pos[0].as_str(), "compress" | "decompress") {
            return Err("uso: codec <compress|decompress> <entrada> -o saida --algoritmo <nome|id> [--frame]".to_string());
        }
    } else if comando == "zip" {
        if pos.is_empty() { return Err("informe ao menos um arquivo para o zip".to_string()); }
    } else if comando == "container" {
        if pos.len() != 2 || !matches!(pos[0].as_str(), "compress" | "decompress") {
            return Err("uso: container <compress|decompress> <entrada> -o saida [--formato auto|gzip|bz2|xz|lzma|zst|br|lz4|lzfse|z|zpaq|lzh]".to_string());
        }
    } else if comando == "tar" {
        if pos.is_empty() { return Err("informe ao menos um arquivo para o tar".to_string()); }
    } else if comando == "untar" {
        if pos.len() != 1 { return Err("informe exatamente um arquivo .tar para o untar".to_string()); }
    } else if pos.len() != 1 {
        return Err("informe exatamente um arquivo de entrada".to_string());
    }
    if frame && comando != "codec" {
        return Err("--frame so pode ser usado com o comando codec".to_string());
    }
    if perfil.is_some() && comando != "compress" {
        return Err("--perfil so pode ser usado com o comando compress".to_string());
    }
    if formato != "auto" && !matches!(comando.as_str(), "container" | "tar" | "untar") {
        return Err("--formato so pode ser usado com container/tar/untar".to_string());
    }
    if !(chunk_mib > 0.0) { return Err("chunk-mib deve ser > 0".to_string()); }
    if chunk_mib > 16.0 { return Err("chunk-mib deve ser <= 16 (limite do núcleo nativo)".to_string()); }
    if podar < 0 { return Err("podar deve ser >= 0".to_string()); }
    if iteracoes < 1 { return Err("iteracoes deve ser >= 1".to_string()); }
    if workers < 0 { return Err("workers deve ser >= 0".to_string()); }
    Ok(Args { comando, entradas: pos, saida, chunk_mib, algoritmo, algoritmo_nome,
              nivel, filtro, metodo, motor, parsing, podar, iteracoes, workers,
              limite_mib, frame, formato, perfil, algoritmo_explicito, nivel_explicito,
              filtro_explicito, progresso, json })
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
            if comando == "zip" || comando == "unzip" || comando == "uncab" { "zip" } else if comando == "un7z" { "7z" } else if comando == "compress" || comando == "decompress" { "gpurar" } else { "deflate" },
            json_esc(saida),
            dados_len, out_len, razao, tempo_ms, mib_s, json_esc(motor), campo_extra
        );
    } else {
        println!("{texto}");
    }
}

// ---------------------------------------------------------------------------
// Onda 4: contêineres standalone, .Z/gzip, ZIP métodos extras e tar+codecs
// ---------------------------------------------------------------------------
fn formato_por_extensao(caminho: &str) -> Option<&'static str> {
    let base = Path::new(caminho).file_name()?.to_str()?.to_ascii_lowercase();
    if base.ends_with(".tar.gz") || base.ends_with(".tgz") { return Some("gzip"); }
    if base.ends_with(".tar.bz2") || base.ends_with(".tbz2") || base.ends_with(".tbz") { return Some("bzip2"); }
    if base.ends_with(".tar.xz") || base.ends_with(".txz") { return Some("xz"); }
    if base.ends_with(".tar.zst") || base.ends_with(".tzst") { return Some("zstd"); }
    if base.ends_with(".tar.br") { return Some("brotli"); }
    if base.ends_with(".tar.lz4") { return Some("lz4"); }
    if base.ends_with(".tar.lzfse") { return Some("lzfse"); }
    if base.ends_with(".tar.lzma") { return Some("lzma"); }
    if base.ends_with(".tar.z") { return Some("z"); }
    if base.ends_with(".tar") { return Some("tar"); }
    let ext = Path::new(&base).extension()?.to_str()?;
    match ext {
        "gz" | "gzip" => Some("gzip"),
        "bz2" | "bzip2" => Some("bzip2"),
        "xz" => Some("xz"),
        "lzma" => Some("lzma"),
        "zst" | "zstd" => Some("zstd"),
        "br" | "brotli" => Some("brotli"),
        "lz4" => Some("lz4"),
        "lzfse" => Some("lzfse"),
        "z" => Some("z"),
        "zpaq" => Some("zpaq"),
        "lzh" | "lha" => Some("lzh"),
        _ => None,
    }
}

fn extensao_do_formato(nome: &str) -> &'static str {
    let low = nome.to_ascii_lowercase();
    match low.as_str() {
        "gzip" | "gz" => "gz",
        "bzip2" | "bz2" => "bz2",
        "xz" => "xz",
        "lzma" => "lzma",
        "zstd" | "zst" => "zst",
        "brotli" | "br" => "br",
        "lz4" => "lz4",
        "lzfse" => "lzfse",
        "z" | "compress" | "lzwz" => "Z",
        "zpaq" => "zpaq",
        "lzh" | "lha" => "lzh",
        _ => "bin",
    }
}

fn resolver_container_compress(core: &Core, formato: &str, saida: &str) -> Result<(i32, String), String> {
    let nome = if formato == "auto" {
        formato_por_extensao(saida).ok_or_else(||
            "com --formato auto informe -o/--saida com extensao conhecida (ou use --formato gzip|bz2|xz|lzma|zst|br|lz4|lzfse|z|zpaq|lzh)".to_string())?
    } else {
        formato
    };
    if nome == "tar" {
        return Err("formato tar pertence ao comando tar/untar (nao ao container)".to_string());
    }
    let id = core.container_id_por_nome(nome);
    if id < 0 {
        return Err(format!("formato de container desconhecido: {nome}"));
    }
    let canon = core.container_nome(id);
    Ok((id, canon))
}

fn resolver_container_decompress(core: &Core, formato: &str, entrada: &str, dados: &[u8]) -> Result<(i32, String), String> {
    if formato == "auto" {
        let mut id = core.container_detectar(dados);
        if id < 0 {
            if let Some(nome) = formato_por_extensao(entrada) {
                if nome != "tar" { id = core.container_id_por_nome(nome); }
            }
        }
        if id < 0 {
            return Err("formato nao reconhecido pelo magic/extensao (use --formato gzip|bz2|xz|lzma|zst|br|lz4|lzfse|z|zpaq|lzh)".to_string());
        }
        return Ok((id, core.container_nome(id)));
    }
    if formato == "tar" {
        return Err("formato tar pertence ao comando tar/untar (nao ao container)".to_string());
    }
    let id = core.container_id_por_nome(formato);
    if id < 0 { return Err(format!("formato de container desconhecido: {formato}")); }
    Ok((id, core.container_nome(id)))
}

fn caminho_saida_container_decompress(entrada: &str) -> PathBuf {
    let p = Path::new(entrada);
    let ext = p.extension().and_then(|e| e.to_str()).map(|s| s.to_ascii_lowercase());
    if let Some(e) = ext {
        if matches!(e.as_str(), "gz" | "gzip" | "bz2" | "bzip2" | "xz" | "lzma" | "zst" |
                                 "zstd" | "br" | "brotli" | "lz4" | "lzfse" | "z" | "zpaq" |
                                 "lzh" | "lha" | "tgz" | "tbz2" | "tbz" | "txz" | "tzst") {
            return p.with_extension("");
        }
    }
    PathBuf::from(format!("{entrada}.out"))
}

fn mini_payload_codec(id: i32, orig: usize, corpo: &[u8]) -> Vec<u8> {
    let mut p = Vec::with_capacity(16 + corpo.len());
    p.extend_from_slice(&[1u8, id as u8, 0, 0, 0, 0, 0, 0]);
    p.extend_from_slice(&(orig as u64).to_le_bytes());
    p.extend_from_slice(corpo);
    p
}

fn decodificar_zip_metodo_extra(core: &Core, method: u16, comp: &[u8],
                                usize_: usize) -> Result<Vec<u8>, String> {
    match method {
        12 => {
            let p = mini_payload_codec(21, usize_, comp);
            core.codec_descomprimir(21, &p, usize_ as u64, false)
        }
        93 => {
            let p = mini_payload_codec(17, usize_, comp);
            core.codec_descomprimir(17, &p, usize_ as u64, false)
        }
        14 => {
            if comp.len() < 9 { return Err("entrada ZIP LZMA truncada".to_string()); }
            let psz = u16::from_le_bytes([comp[2], comp[3]]) as usize;
            if psz != 5 || 4 + psz >= comp.len() {
                return Err("propriedades LZMA do ZIP invalidas".to_string());
            }
            let mut alone = Vec::with_capacity(13 + comp.len() - 4 - psz);
            alone.extend_from_slice(&comp[4..4 + psz]);
            alone.extend_from_slice(&[0xFFu8; 8]);
            alone.extend_from_slice(&comp[4 + psz..]);
            let p = mini_payload_codec(19, usize_, &alone);
            core.codec_descomprimir(19, &p, usize_ as u64, false)
        }
        _ => Err(format!("metodo ZIP nao suportado ({method})")),
    }
}

fn put_octal_tar(dst: &mut [u8], val: u64) -> Result<(), String> {
    if dst.is_empty() { return Err("campo tar vazio".to_string()); }
    let w = dst.len() - 1;
    let s = format!("{:0width$o}", val, width = w);
    if s.len() > w { return Err("valor grande demais para campo octal do tar".to_string()); }
    dst[..s.len()].copy_from_slice(s.as_bytes());
    dst[dst.len() - 1] = 0;
    Ok(())
}

fn escrever_tar(entradas: &[String]) -> Result<(Vec<u8>, Vec<String>, u64), String> {
    let mut buf: Vec<u8> = Vec::new();
    let mut nomes: Vec<String> = Vec::new();
    let mut total_orig: u64 = 0;
    for ent in entradas {
        let p = Path::new(ent);
        let meta = fs::metadata(p).map_err(|e| format!("erro lendo metadados de {ent}: {e}"))?;
        if !meta.is_file() {
            return Err(format!("tar: apenas arquivos regulares sao suportados (sem pastas/symlinks): {ent}"));
        }
        let nome = p.file_name().and_then(|n| n.to_str())
            .ok_or_else(|| format!("nome invalido: {ent}"))?.to_string();
        let nb = nome.as_bytes();
        if nb.is_empty() || nb.len() > 100 { return Err(format!("nome grande demais para tar ustar: {nome}")); }
        if nomes.contains(&nome) { return Err(format!("nome duplicado no tar: {nome}")); }
        let dados = fs::read(p).map_err(|e| format!("erro lendo {ent}: {e}"))?;
        if dados.len() as u64 >= (1u64 << 33) {
            return Err(format!("arquivo grande demais para tar: {ent}"));
        }
        let mtime = meta.modified().ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|d| d.as_secs()).unwrap_or(0);
        let mut hdr = [0u8; 512];
        hdr[..nb.len()].copy_from_slice(nb);
        put_octal_tar(&mut hdr[100..108], 0o644)?;
        put_octal_tar(&mut hdr[108..116], 0)?;
        put_octal_tar(&mut hdr[116..124], 0)?;
        put_octal_tar(&mut hdr[124..136], dados.len() as u64)?;
        put_octal_tar(&mut hdr[136..148], mtime)?;
        hdr[156] = b'0';
        hdr[257..263].copy_from_slice(b"ustar\0");
        hdr[263..265].copy_from_slice(b"00");
        for b in &mut hdr[148..156] { *b = b' '; }
        let soma: u64 = hdr.iter().map(|&b| b as u64).sum();
        let cs = format!("{:06o}\0 ", soma);
        if cs.len() != 8 { return Err("checksum tar invalido".to_string()); }
        hdr[148..156].copy_from_slice(cs.as_bytes());
        buf.extend_from_slice(&hdr);
        buf.extend_from_slice(&dados);
        let pad = (512 - (dados.len() % 512)) % 512;
        buf.resize(buf.len() + pad, 0);
        total_orig += dados.len() as u64;
        nomes.push(nome);
    }
    buf.resize(buf.len() + 1024, 0);
    Ok((buf, nomes, total_orig))
}

fn parse_octal_tar(campo: &[u8]) -> Result<u64, String> {
    let mut ini = 0usize;
    let mut fim = campo.len();
    while ini < fim && (campo[ini] == 0 || campo[ini] == b' ') { ini += 1; }
    while fim > ini && (campo[fim - 1] == 0 || campo[fim - 1] == b' ') { fim -= 1; }
    if ini == fim { return Ok(0); }
    let s = std::str::from_utf8(&campo[ini..fim]).map_err(|_| "campo octal tar invalido".to_string())?;
    u64::from_str_radix(s, 8).map_err(|_| format!("campo octal tar invalido: {s:?}"))
}

fn campo_cstr_tar(campo: &[u8]) -> String {
    let fim = campo.iter().position(|&b| b == 0).unwrap_or(campo.len());
    String::from_utf8_lossy(&campo[..fim]).to_string()
}

fn normalizar_caminho_tar(nome: &str) -> Result<String, String> {
    if nome.contains('\\') || nome.contains(':') || nome.starts_with('/') {
        return Err(format!("caminho inseguro no tar: {nome:?}"));
    }
    let mut s = nome;
    while let Some(rest) = s.strip_prefix("./") { s = rest; }
    while s.ends_with('/') { s = &s[..s.len() - 1]; }
    if s.is_empty() || s == "." { return Ok(String::new()); }
    let mut partes: Vec<&str> = Vec::new();
    for seg in s.split('/') {
        if seg.is_empty() || seg == "." || seg == ".." {
            return Err(format!("caminho inseguro no tar: {nome:?}"));
        }
        partes.push(seg);
    }
    Ok(partes.join("/"))
}

fn extrair_tar(tar: &[u8], out_dir: &Path, limite_bytes: u64) -> Result<(Vec<String>, u64), String> {
    if tar.len() < 1024 || tar.len() % 512 != 0 {
        return Err("tar invalido/truncado (tamanho nao multiplo de 512 ou sem blocos finais)".to_string());
    }
    fs::create_dir_all(out_dir).map_err(|e| format!("erro criando {}: {e}", out_dir.display()))?;
    let mut arquivos: Vec<String> = Vec::new();
    let mut total: u64 = 0;
    let mut pos = 0usize;
    let mut fim = false;
    while pos + 512 <= tar.len() {
        let hdr = &tar[pos..pos + 512];
        if hdr.iter().all(|&b| b == 0) {
            if pos + 1024 > tar.len() {
                return Err("tar truncado (segundo bloco zero ausente)".to_string());
            }
            if tar[pos..].iter().any(|&b| b != 0) {
                return Err("tar: dados nao-zero apos bloco final".to_string());
            }
            fim = true;
            break;
        }
        let esperado = parse_octal_tar(&hdr[148..156])?;
        let mut soma: u64 = 256;
        for (i, &b) in hdr.iter().enumerate() {
            if !(148..156).contains(&i) { soma += b as u64; }
        }
        if soma != esperado {
            return Err(format!("tar: checksum invalido em offset {pos} (esperado {:o}, calculado {:o})", esperado, soma));
        }
        let size = parse_octal_tar(&hdr[124..136])?;
        if size > usize::MAX as u64 { return Err("tar: tamanho grande demais".to_string()); }
        let size = size as usize;
        let nome = campo_cstr_tar(&hdr[0..100]);
        let prefixo = campo_cstr_tar(&hdr[345..500]);
        let completo = if prefixo.is_empty() { nome } else { format!("{prefixo}/{nome}") };
        let rel = normalizar_caminho_tar(&completo)?;
        let tipo = hdr[156];
        let data_pos = pos + 512;
        let data_fim = data_pos.checked_add(size).ok_or_else(|| "tar: size overflow".to_string())?;
        if data_fim > tar.len() { return Err(format!("tar: entrada truncada: {completo:?}")); }
        let pad = (512 - (size % 512)) % 512;
        let prox = data_fim.checked_add(pad).ok_or_else(|| "tar: padding overflow".to_string())?;
        if prox > tar.len() { return Err(format!("tar: padding truncado em {completo:?}")); }
        if tipo == b'5' {
            if size != 0 { return Err(format!("tar: diretorio com tamanho != 0: {completo:?}")); }
            if !rel.is_empty() {
                let mut destino = out_dir.to_path_buf();
                for seg in rel.split('/') { destino.push(seg); }
                fs::create_dir_all(&destino).map_err(|e| format!("erro criando pasta {}: {e}", destino.display()))?;
            }
        } else if tipo == 0 || tipo == b'0' {
            if rel.is_empty() { return Err(format!("tar: arquivo com nome vazio/invalido: {completo:?}")); }
            total = total.checked_add(size as u64).ok_or_else(|| "tar: total overflow".to_string())?;
            if total > limite_bytes {
                return Err(format!("limite de extração excedido (tar bomb?): limite {} MiB", limite_bytes / (1024 * 1024)));
            }
            let mut destino = out_dir.to_path_buf();
            for seg in rel.split('/') { destino.push(seg); }
            if let Some(par) = destino.parent() {
                if !par.as_os_str().is_empty() {
                    fs::create_dir_all(par).map_err(|e| format!("erro criando pasta {}: {e}", par.display()))?;
                }
            }
            fs::write(&destino, &tar[data_pos..data_fim])
                .map_err(|e| format!("erro escrevendo {}: {e}", destino.display()))?;
            arquivos.push(rel);
        } else {
            return Err(format!("tar: tipo de entrada nao suportado (0x{tipo:02x}) em {completo:?}"));
        }
        pos = prox;
    }
    if !fim { return Err("tar: blocos finais ausentes/truncado".to_string()); }
    Ok((arquivos, total))
}

fn pasta_untar_padrao(entrada: &str) -> PathBuf {
    let base = Path::new(entrada).file_name().and_then(|s| s.to_str()).unwrap_or("extraido");
    let low = base.to_ascii_lowercase();
    for suf in [".tar.gz", ".tar.bz2", ".tar.xz", ".tar.zst", ".tar.br", ".tar.lz4",
                ".tar.lzfse", ".tar.lzma", ".tar.z", ".tar", ".tgz", ".tbz2", ".tbz",
                ".txz", ".tzst"] {
        if low.ends_with(suf) {
            let stem = &base[..base.len() - suf.len()];
            return PathBuf::from(if stem.is_empty() { "extraido" } else { stem });
        }
    }
    let stem = Path::new(base).file_stem().and_then(|s| s.to_str()).unwrap_or("");
    PathBuf::from(if stem.is_empty() { "extraido" } else { stem })
}

fn rodar(args: &Args, core: &Core) -> Result<(), String> {
    let chunk = ((args.chunk_mib * (1024.0 * 1024.0)) as u64).max(1);
    let limite_bytes = args.limite_mib.saturating_mul(1024 * 1024);
    let parsing_i: i32 = if args.parsing == "otimo" { 1 } else { 0 };
    if args.progresso {
        definir_comando_progresso(&args.comando);
    }
    let mut nivel_ef = args.nivel;
    let mut filtro_ef = args.filtro;
    let mut alg_id = if let Some(nome) = &args.algoritmo_nome {
        let c = CString::new(nome.as_str()).map_err(|_| "algoritmo inválido".to_string())?;
        let id = unsafe { (core.codec_id_por_nome)(c.as_ptr()) };
        if id < 0 {
            return Err(format!("algoritmo desconhecido: {nome} (use 'gpurar-native codecs')"));
        }
        id
    } else {
        args.algoritmo
    };
    if let Some(perfil) = &args.perfil {
        let (pa, pn, pf) = match perfil.as_str() {
            "rapido" => (3i32, 0i32, 0i32),
            "equilibrado" => (17, 3, 0),
            "maximo" => (20, 9, 0),
            v => return Err(format!("perfil desconhecido: {v}")),
        };
        if !args.algoritmo_explicito { alg_id = pa; }
        if !args.nivel_explicito { nivel_ef = pn; }
        if !args.filtro_explicito { filtro_ef = pf; }
    }
    if args.comando == "codecs" {
        let total = unsafe { (core.codec_total)() };
        let mut itens: Vec<String> = Vec::new();
        for idx in 0..total {
            let mut info = codec_info_vazia();
            let rc = unsafe { (core.codec_info_indice)(idx, &mut info) };
            if rc != 0 {
                return Err(core.ultimo_erro());
            }
            let nome = campo_cstr(&info.nome);
            let desc = campo_cstr(&info.descricao);
            let lic = campo_cstr(&info.licenca);
            let estado = if info.implementado != 0 {
                "implementado"
            } else if info.id == 0 {
                "reservado"
            } else if info.faixa == (b'B' as i32) {
                "fora-escopo"
            } else {
                "planejado"
            };
            let faixa = if info.faixa > 0 && info.faixa < 128 {
                ((info.faixa as u8) as char).to_string()
            } else {
                "?".to_string()
            };
            if args.json {
                itens.push(format!(
                    "{{\"id\": {}, \"nome\": \"{}\", \"estado\": \"{}\", \"faixa\": \"{}\", \"implementado\": {}, \"gpu\": {}, \"nivel_min\": {}, \"nivel_max\": {}, \"filtros\": {}, \"licenca\": \"{}\", \"descricao\": \"{}\"}}",
                    info.id, json_esc(&nome), estado, faixa,
                    if info.implementado != 0 { "true" } else { "false" },
                    if info.gpu != 0 { "true" } else { "false" },
                    info.nivel_min, info.nivel_max, info.filtros,
                    json_esc(&lic), json_esc(&desc)
                ));
            } else {
                println!(
                    "{:>3}  {:<10} {:<12} faixa={} gpu={} filtros=0x{:x}  {}  - {}",
                    info.id, nome, estado, faixa,
                    if info.gpu != 0 { "sim" } else { "nao" },
                    info.filtros, lic, desc
                );
            }
        }
        if args.json {
            println!(
                "{{\"ok\": true, \"comando\": \"codecs\", \"total\": {}, \"codecs\": [{}]}}",
                total,
                itens.join(", ")
            );
        }
        return Ok(());
    }
    // --motor cuda força a GPU; auto escolhe pelo limiar de cada comando.
    let escolher_cuda = |comando: &str, tamanho: u64| -> Result<Option<CudaMotor>, String> {
        if args.motor == "cpu" {
            return Ok(None);
        }
        // Codecs LZ da Onda 1: o batch CUDA esta disponivel, mas ainda e mais
        // lento que o CPU em CPU unica; no modo auto mantemos CPU e so usamos
        // a GPU com --motor cuda explicito (ver docs/resultados.md).
        if args.motor == "auto" && matches!(comando, "compress_lz" | "decompress_lz") {
            return Ok(None);
        }
        let limiar: u64 = match comando {
            "compress" => LIMIAR_CUDA_COMP,
            "decompress" => LIMIAR_CUDA_DECOMP,
            "compress_lz" | "decompress_lz" => LIMIAR_CUDA_LZ,
            "deflate" | "zip" => LIMIAR_CUDA_DEFLATE,
            _ => LIMIAR_CUDA_INFLATE,
        };
        let quer = args.motor == "cuda" || (args.motor == "auto" && tamanho >= limiar);
        if !quer {
            return Ok(None);
        }
        match CudaMotor::carregar() {
            Ok(m) => {
                if unsafe { (m.disponivel)() } != 0 {
                    Ok(Some(m))
                } else if args.motor == "cuda" {
                    Err("motor CUDA solicitado, mas nenhum device CUDA está disponível".to_string())
                } else {
                    Ok(None)
                }
            }
            Err(e) => {
                if args.motor == "cuda" { Err(e) } else { Ok(None) }
            }
        }
    };
    let t0 = Instant::now();
    match args.comando.as_str() {
        "compress" | "decompress" | "deflate" | "inflate" => {
            let entrada = &args.entradas[0];
            let dados = fs::read(entrada).map_err(|e| format!("erro lendo {entrada}: {e}"))?;
            let eh_compress = args.comando == "compress" || args.comando == "deflate";
            // inflate em stream única é sempre CPU: uma thread CUDA decodifica
            // ~5 MiB/s (o núcleo CPU faz 200-300 MiB/s). O inflate CUDA é usado
            // em lote no unzip quando há muitas entradas pequenas.
            if args.comando == "inflate" && args.motor == "cuda" {
                return Err("inflate CUDA é em lote (unzip); use --motor auto/cpu para stream única".to_string());
            }
            if args.comando == "compress" {
                if alg_id < 1 {
                    return Err("algoritmo 0 (stored) não pode ser usado para comprimir".to_string());
                }
                let mut info = codec_info_vazia();
                let rc = unsafe { (core.codec_info_id)(alg_id, &mut info) };
                if rc != 0 {
                    return Err(format!("algoritmo inválido: {alg_id} (use 'gpurar-native codecs')"));
                }
                let nome = campo_cstr(&info.nome);
                if info.implementado == 0 {
                    return Err(format!(
                        "codec {nome} (id {alg_id}) não está implementado nesta build (veja 'gpurar-native codecs')"
                    ));
                }
                if (alg_id == 1 || alg_id == 2) && (nivel_ef != 0 || filtro_ef != 0) {
                    return Err("alg1/alg2 não aceitam --nivel/--filtro; use um codec novo (rle, lzss, lzw, lzrw, lzp, huffman, deflate)".to_string());
                }
                let sem_niveis = info.nivel_min == 0 && info.nivel_max == 0;
                if sem_niveis {
                    if nivel_ef != 0 {
                        return Err(format!("codec {nome} não aceita nível (use 0)"));
                    }
                } else if nivel_ef != 0 && (nivel_ef < info.nivel_min || nivel_ef > info.nivel_max) {
                    return Err(format!(
                        "codec {nome} aceita nível 0 (padrão) ou {}..{}",
                        info.nivel_min, info.nivel_max
                    ));
                }
                if filtro_ef < 0 || (filtro_ef != 0 && (info.filtros & (1 << filtro_ef)) == 0) {
                    return Err(format!("codec {nome} não suporta o filtro selecionado"));
                }
            }
            let suporta_gpu_lz = |id: i32| matches!(id, 3 | 4 | 5 | 9 | 25);
            let cuda = if args.comando == "inflate" {
                None
            } else if args.comando == "compress" {
                if alg_id <= 2 {
                    escolher_cuda("compress", dados.len() as u64)?
                } else if suporta_gpu_lz(alg_id) {
                    escolher_cuda("compress_lz", dados.len() as u64)?
                } else {
                    None
                }
            } else if args.comando == "decompress" {
                let hdr = if dados.len() >= 8 && &dados[..6] == b"GPURAR" {
                    dados[7]
                } else {
                    0
                };
                if hdr > 2 {
                    if suporta_gpu_lz(hdr as i32) {
                        escolher_cuda("decompress_lz", dados.len() as u64)?
                    } else {
                        None
                    }
                } else {
                    escolher_cuda("decompress", dados.len() as u64)?
                }
            } else {
                escolher_cuda(&args.comando, dados.len() as u64)?
            };
            let out = match args.comando.as_str() {
                "compress" => match &cuda {
                    Some(g) => g.comprimir_ex(&dados, chunk, alg_id, nivel_ef, filtro_ef, args.progresso)?,
                    None => core.comprimir_ex(&dados, chunk, alg_id, nivel_ef, filtro_ef, args.progresso)?,
                },
                "decompress" => match &cuda {
                    Some(g) => g.descomprimir(&dados, limite_bytes, args.progresso)?,
                    None => core.descomprimir(&dados, limite_bytes, args.progresso)?,
                },
                "deflate" => match &cuda {
                    Some(g) => g.deflate_compress(&dados, chunk, parsing_i, args.podar,
                                                  args.iteracoes, args.workers, args.progresso)?,
                    None => core.deflate_compress(&dados, chunk, parsing_i, args.podar,
                                                  args.iteracoes, args.workers, args.progresso)?,
                },
                _ => core.deflate_decompress(&dados, limite_bytes, args.progresso)?,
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
                "\"entrada\": \"{}\", \"algoritmo\": {}, \"nivel\": {}, \"filtro\": {}, \"perfil\": \"{}\", \"chunk_mib\": {}",
                json_esc(entrada), alg_id, nivel_ef, filtro_ef,
                json_esc(args.perfil.as_deref().unwrap_or("")), args.chunk_mib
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
        "codec" => {
            let acao = args.entradas[0].as_str();
            let entrada = &args.entradas[1];
            let dados = fs::read(entrada).map_err(|e| format!("erro lendo {entrada}: {e}"))?;
            let eh_compress = acao == "compress";
            if alg_id < 3 {
                return Err("comando codec cobre IDs >= 3; use compress/decompress para alg1/alg2".to_string());
            }
            let mut info = codec_info_vazia();
            let rc = unsafe { (core.codec_info_id)(alg_id, &mut info) };
            if rc != 0 {
                return Err(format!("algoritmo inválido: {alg_id} (use 'gpurar-native codecs')"));
            }
            let nome = campo_cstr(&info.nome);
            if info.implementado == 0 {
                return Err(format!(
                    "codec {nome} (id {alg_id}) não está implementado nesta build (veja 'gpurar-native codecs')"
                ));
            }
            let sem_niveis = info.nivel_min == 0 && info.nivel_max == 0;
            if sem_niveis {
                if args.nivel != 0 {
                    return Err(format!("codec {nome} não aceita nível (use 0)"));
                }
            } else if args.nivel != 0 && (args.nivel < info.nivel_min || args.nivel > info.nivel_max) {
                return Err(format!(
                    "codec {nome} aceita nível 0 (padrão) ou {}..{}",
                    info.nivel_min, info.nivel_max
                ));
            }
            if args.frame {
                if alg_id != 3 && alg_id != 4 {
                    return Err("--frame só é suportado para lz4 (3) e snappy (4)".to_string());
                }
                if args.filtro != 0 {
                    return Err("--frame não aceita --filtro".to_string());
                }
            } else if args.filtro < 0 || (args.filtro != 0 && (info.filtros & (1 << args.filtro)) == 0) {
                return Err(format!("codec {nome} não suporta o filtro selecionado"));
            }
            let t0 = Instant::now();
            let out = if args.frame {
                if eh_compress {
                    core.codec_frame_comprimir(alg_id, &dados, args.nivel, args.progresso)?
                } else {
                    core.codec_frame_descomprimir(alg_id, &dados, limite_bytes, args.progresso)?
                }
            } else if eh_compress {
                core.codec_comprimir(alg_id, &dados, args.nivel, args.filtro, args.progresso)?
            } else {
                core.codec_descomprimir(alg_id, &dados, limite_bytes, args.progresso)?
            };
            let dt = t0.elapsed().as_secs_f64();
            let in_len = dados.len() as f64;
            let out_len = out.len() as f64;
            let saida: PathBuf = match &args.saida {
                Some(s) => PathBuf::from(s),
                None => {
                    if eh_compress {
                        PathBuf::from(format!("{entrada}.codec"))
                    } else {
                        PathBuf::from(format!("{entrada}.out"))
                    }
                }
            };
            fs::write(&saida, &out).map_err(|e| format!("erro escrevendo {}: {e}", saida.display()))?;
            let (razao, mib_s) = if eh_compress {
                (if out_len > 0.0 { in_len / out_len } else { 0.0 },
                 if dt > 0.0 { in_len / (1 << 20) as f64 / dt } else { 0.0 })
            } else {
                (if in_len > 0.0 { out_len / in_len } else { 0.0 },
                 if dt > 0.0 { out_len / (1 << 20) as f64 / dt } else { 0.0 })
            };
            let tempo_ms = dt * 1000.0;
            let formato = if args.frame { "frame" } else { "payload" };
            if args.json {
                println!(
                    "{{\"ok\": true, \"comando\": \"codec\", \"acao\": \"{}\", \"formato\": \"{}\", \"saida\": \"{}\", \"entrada_bytes\": {}, \"saida_bytes\": {}, \"razao\": {:.4}, \"tempo_ms\": {:.2}, \"mib_s\": {:.2}, \"motor\": \"nativo_cpu\", \"algoritmo\": {}, \"algoritmo_nome\": \"{}\", \"frame\": {}, \"nivel\": {}, \"filtro\": {}}}",
                    acao, formato, json_esc(&saida.to_string_lossy()), dados.len(), out.len(),
                    razao, tempo_ms, mib_s, alg_id, json_esc(&nome),
                    if args.frame { "true" } else { "false" }, args.nivel, args.filtro
                );
            } else {
                println!(
                    "{} -> {}: {} -> {} bytes (razão {:.2}x, {:.1} MiB/s, {:.1} ms, nativo CPU, codec {}{})",
                    entrada, saida.display(), dados.len(), out.len(), razao, mib_s, tempo_ms,
                    nome, if args.frame { " frame" } else { "" }
                );
            }
            Ok(())
        }
        "container" => {
            let acao = args.entradas[0].as_str();
            let entrada = &args.entradas[1];
            let dados = fs::read(entrada).map_err(|e| format!("erro lendo {entrada}: {e}"))?;
            let eh_compress = acao == "compress";
            let t0 = Instant::now();
            let (id, nome, out, out_path) = if eh_compress {
                let out_path = match &args.saida {
                    Some(s) => PathBuf::from(s),
                    None => {
                        if args.formato == "auto" {
                            return Err("com --formato auto informe -o/--saida com extensao conhecida (ou use --formato)".to_string());
                        }
                        PathBuf::from(format!("{}.{}", entrada, extensao_do_formato(&args.formato)))
                    }
                };
                let (id, nome) = resolver_container_compress(core, &args.formato,
                                                             &out_path.to_string_lossy())?;
                let out = core.container_comprimir(id, &dados, args.nivel, args.progresso)?;
                (id, nome, out, out_path)
            } else {
                let (id, nome) = resolver_container_decompress(core, &args.formato, entrada, &dados)?;
                let out = core.container_descomprimir(id, &dados, limite_bytes, args.progresso)?;
                let out_path = match &args.saida {
                    Some(s) => PathBuf::from(s),
                    None => caminho_saida_container_decompress(entrada),
                };
                (id, nome, out, out_path)
            };
            fs::write(&out_path, &out).map_err(|e| format!("erro escrevendo {}: {e}", out_path.display()))?;
            let dt = t0.elapsed().as_secs_f64();
            let tempo_ms = dt * 1000.0;
            let in_len = dados.len() as f64;
            let out_len = out.len() as f64;
            let (razao, mib_s) = if eh_compress {
                (if out_len > 0.0 { in_len / out_len } else { 0.0 },
                 if dt > 0.0 { in_len / (1 << 20) as f64 / dt } else { 0.0 })
            } else {
                (if in_len > 0.0 { out_len / in_len } else { 0.0 },
                 if dt > 0.0 { out_len / (1 << 20) as f64 / dt } else { 0.0 })
            };
            if args.json {
                println!(
                    "{{\"ok\": true, \"comando\": \"container\", \"acao\": \"{}\", \"formato\": \"{}\", \"formato_id\": {}, \"saida\": \"{}\", \"entrada_bytes\": {}, \"saida_bytes\": {}, \"razao\": {:.4}, \"tempo_ms\": {:.2}, \"mib_s\": {:.2}, \"nivel\": {}, \"motor\": \"nativo_cpu\"}}",
                    acao, json_esc(&nome), id, json_esc(&out_path.to_string_lossy()),
                    dados.len(), out.len(), razao, tempo_ms, mib_s, args.nivel
                );
            } else {
                println!(
                    "{} ({}) -> {}: {} -> {} bytes (razao {:.2}x, {:.1} MiB/s, {:.1} ms, nativo CPU)",
                    entrada, nome, out_path.display(), dados.len(), out.len(), razao, mib_s, tempo_ms
                );
            }
            Ok(())
        }
        "tar" => {
            let out_path = match &args.saida {
                Some(s) => PathBuf::from(s),
                None => PathBuf::from(format!("{}.tar", args.entradas[0])),
            };
            let out_str = out_path.to_string_lossy().to_string();
            let formato_pedido = if args.formato == "auto" {
                formato_por_extensao(&out_str).ok_or_else(||
                    "formato auto: extensao desconhecida na saida (use -o arq.tar[.gz|.bz2|.xz|.zst|.br|.lz4|.lzfse|.lzma] ou --formato)".to_string())?.to_string()
            } else {
                args.formato.clone()
            };
            let (tar_bytes, nomes, total_orig) = escrever_tar(&args.entradas)?;
            let tar_len = tar_bytes.len();
            let (out, formato_nome): (Vec<u8>, String) = if formato_pedido == "tar" {
                (tar_bytes, "tar".to_string())
            } else {
                let id = core.container_id_por_nome(&formato_pedido);
                if id < 0 { return Err(format!("formato de compressao desconhecido para tar: {formato_pedido}")); }
                let canon = core.container_nome(id);
                let comp = core.container_comprimir(id, &tar_bytes, args.nivel, args.progresso)?;
                (comp, canon)
            };
            fs::write(&out_path, &out).map_err(|e| format!("erro escrevendo {}: {e}", out_path.display()))?;
            let nomes_json: Vec<String> = nomes.iter().map(|n| format!("\"{}\"", json_esc(n))).collect();
            if args.json {
                println!(
                    "{{\"ok\": true, \"comando\": \"tar\", \"formato\": \"{}\", \"saida\": \"{}\", \"entrada_bytes\": {}, \"tar_bytes\": {}, \"saida_bytes\": {}, \"n_arquivos\": {}, \"arquivos\": [{}], \"nivel\": {}, \"motor\": \"nativo_cpu\"}}",
                    json_esc(&formato_nome), json_esc(&out_str), total_orig, tar_len, out.len(),
                    nomes.len(), nomes_json.join(", "), args.nivel
                );
            } else {
                println!("{} arquivo(s) -> {} ({}): {} bytes de dados, tar {} bytes, saida {} bytes",
                         nomes.len(), out_path.display(), formato_nome, total_orig, tar_len, out.len());
            }
            Ok(())
        }
        "untar" => {
            let entrada = &args.entradas[0];
            let blob = fs::read(entrada).map_err(|e| format!("erro lendo {entrada}: {e}"))?;
            let mut descomp: Option<Vec<u8>> = None;
            let mut formato_nome = "tar".to_string();
            if args.formato != "tar" {
                let (id_opt, nome_opt) = if args.formato == "auto" {
                    let id = core.container_detectar(&blob);
                    if id >= 0 {
                        (id, core.container_nome(id))
                    } else {
                        match formato_por_extensao(entrada) {
                            Some("tar") | None => (-1, "tar".to_string()),
                            Some(f) => {
                                let id = core.container_id_por_nome(f);
                                if id < 0 { return Err(format!("formato nao reconhecido: {f}")); }
                                (id, core.container_nome(id))
                            }
                        }
                    }
                } else {
                    let id = core.container_id_por_nome(&args.formato);
                    if id < 0 { return Err(format!("formato de container desconhecido: {}", args.formato)); }
                    (id, core.container_nome(id))
                };
                if id_opt >= 0 {
                    descomp = Some(core.container_descomprimir(id_opt, &blob, limite_bytes, args.progresso)?);
                    formato_nome = nome_opt;
                }
            }
            let tar_slice: &[u8] = descomp.as_deref().unwrap_or(&blob);
            let out_dir = match &args.saida {
                Some(s) => PathBuf::from(s),
                None => pasta_untar_padrao(entrada),
            };
            let (arquivos, total) = extrair_tar(tar_slice, &out_dir, limite_bytes)?;
            let arqs_json: Vec<String> = arquivos.iter().map(|n| format!("\"{}\"", json_esc(n))).collect();
            if args.json {
                println!(
                    "{{\"ok\": true, \"comando\": \"untar\", \"formato\": \"{}\", \"saida\": \"{}\", \"entrada_bytes\": {}, \"saida_bytes\": {}, \"n_arquivos\": {}, \"arquivos\": [{}], \"motor\": \"nativo_cpu\"}}",
                    json_esc(&formato_nome), json_esc(&out_dir.to_string_lossy()), blob.len(), total,
                    arquivos.len(), arqs_json.join(", ")
                );
            } else {
                println!("{} -> {}/: {} arquivo(s), {} bytes extraidos (formato {})",
                         entrada, out_dir.display(), arquivos.len(), total, formato_nome);
            }
            Ok(())
        }
        "zip" => {
            let mut buf: Vec<u8> = Vec::new();
            let mut central: Vec<u8> = Vec::new();
            let mut nomes: Vec<String> = Vec::new();
            let mut total_in: usize = 0;
            // nome, metodo, crc, csize, usize, offset
            let mut infos: Vec<(String, u16, u32, u32, u32, u32)> = Vec::new();
            let total_in_est: u64 = args.entradas.iter()
                .map(|e| fs::metadata(e).map(|m| m.len()).unwrap_or(0)).sum();
            let cuda_zip = escolher_cuda("zip", total_in_est)?;
            let date: u16 = ((2026 - 1980) << 9) | (12 << 5) | 20;
            for ent in &args.entradas {
                if infos.len() >= 0xFFFE { return Err("ZIP com entradas demais (limite 65534)".to_string()); }
                let p = Path::new(ent);
                let nome = p.file_name().and_then(|n| n.to_str()).ok_or_else(|| format!("nome inválido: {ent}"))?.to_string();
                if nomes.contains(&nome) { return Err(format!("nome duplicado no ZIP: {nome}")); }
                let dados = fs::read(p).map_err(|e| format!("erro lendo {ent}: {e}"))?;
                if dados.len() > 0xFFFFFFFE || nome.len() > 0xFFFF { return Err(format!("entrada grande demais para ZIP: {ent}")); }
                total_in += dados.len();
                let comp = match &cuda_zip {
                    Some(g) => g.deflate_compress(&dados, chunk, parsing_i, args.podar,
                                                  args.iteracoes, args.workers, false)?,
                    None => core.deflate_compress(&dados, chunk, parsing_i, args.podar,
                                                  args.iteracoes, args.workers, false)?,
                };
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
                if args.progresso {
                    emitir_progresso_json("zip", total_in as u64, total_in_est.max(total_in as u64));
                }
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
            let versao_core = match &cuda_zip { Some(g) => g.versao(), None => core.versao() };
            let motor_txt = if cuda_zip.is_some() { "nativo CUDA" } else { "nativo CPU" };
            let txt = format!(
                "{} arquivo(s) -> {}: {} -> {} bytes (razão {:.2}x, {:.1} MiB/s, {:.1} ms, {}, core {})",
                infos.len(), out_path.display(), total_in, buf.len(), razao, mib_s, tempo_ms,
                motor_txt, versao_core
            );
            let entradas_json: Vec<String> = args.entradas.iter().map(|e| format!("\"{}\"", json_esc(e))).collect();
            let nomes_json: Vec<String> = nomes.iter().map(|e| format!("\"{}\"", json_esc(e))).collect();
            let extra = format!(
                "\"entrada\": [{}], \"entradas\": [{}], \"metodo\": \"{}\", \"chunk_mib\": {}",
                entradas_json.join(", "), nomes_json.join(", "), args.metodo, args.chunk_mib
            );
            let motor_json = if cuda_zip.is_some() {
                format!("nativo_cuda_core_{versao_core}")
            } else {
                format!("nativo_cpu_core_{versao_core}")
            };
            emitir_final("zip", total_in, buf.len(), &out_path.to_string_lossy(), razao, mib_s,
                         tempo_ms, &motor_json, &txt, args.json, &extra);
            Ok(())
        }
        "unzip" => {
            let entrada = &args.entradas[0];
            let blob = fs::read(entrada).map_err(|e| format!("erro lendo {entrada}: {e}"))?;
            let cuda = escolher_cuda("unzip", blob.len() as u64)?;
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

            struct EntradaZip {
                nome: String,
                destino: PathBuf,
                method: u16,
                crc: u32,
                csize: usize,
                usize_: usize,
                data_off: usize,
            }
            let out_raiz = out_dir.clone();
            let mut entradas: Vec<EntradaZip> = Vec::new();
            let mut total_declarado: u64 = 0;
            let mut q = cd_off;
            // 1ª passada: valida cabeçalhos, caminhos e limites sem decodificar
            for _ in 0..n_total {
                if q + 46 > cd_off + cd_size || &blob[q..q + 4] != b"PK\x01\x02" {
                    return Err("entrada central inválida".to_string());
                }
                let flags = u16at(q + 8);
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
                    || total_declarado.saturating_add(usize_ as u64) > limite_bytes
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
                if flags & 0x0001 != 0 {
                    return Err(format!("entrada ZIP criptografada nao suportada: {nome:?}"));
                }
                if !matches!(method, 0 | 8 | 12 | 14 | 93) {
                    return Err(format!("metodo ZIP nao suportado ({method}) em {nome:?}"));
                }
                if method == 0 && csize != usize_ {
                    return Err(format!("entrada {nome:?} armazenada com tamanho divergente"));
                }
                // caminho seguro: sem absoluto, drive, '..' ou segmentos vazios
                let nome_norm = nome.replace('\\', "/");
                if nome_norm.starts_with('/') || nome_norm.contains(':') ||
                    nome_norm.split('/').any(|seg| seg.is_empty() || seg == "." || seg == "..") {
                    return Err(format!("caminho inseguro no ZIP: {nome:?}"));
                }
                let mut destino = out_raiz.clone();
                for seg in nome_norm.split('/') { destino.push(seg); }
                total_declarado += usize_ as u64;
                entradas.push(EntradaZip { nome, destino, method, crc, csize, usize_, data_off });
            }
            fs::create_dir_all(&out_dir).map_err(|e| format!("erro criando {}: {e}", out_dir.display()))?;
            let mut arquivos: Vec<String> = Vec::new();
            let mut total_escrito: u64 = 0;
            let mut usou_gpu = false;
            let escrever = |e: &EntradaZip, dados: &[u8]| -> Result<(), String> {
                if let Some(par) = e.destino.parent() {
                    if !par.as_os_str().is_empty() {
                        fs::create_dir_all(par).map_err(|err| format!("erro criando pasta: {err}"))?;
                    }
                }
                fs::write(&e.destino, dados)
                    .map_err(|err| format!("erro escrevendo {}: {err}", e.destino.display()))?;
                Ok(())
            };
            // método 0 (stored): valida tamanho/CRC e escreve
            for e in entradas.iter().filter(|e| e.method == 0) {
                let dados = &blob[e.data_off..e.data_off + e.csize];
                if dados.len() != e.usize_ {
                    return Err(format!("entrada {:?} decodificou {} != {}", e.nome, dados.len(), e.usize_));
                }
                if core.crc32(dados) != e.crc { return Err(format!("CRC32 não confere em {:?}", e.nome)); }
                escrever(e, dados)?;
                arquivos.push(e.nome.clone());
                total_escrito += dados.len() as u64;
                if args.progresso {
                    emitir_progresso_json("unzip", total_escrito, total_declarado);
                }
            }
            // metodos extras (leitura): 12 bzip2, 14 LZMA, 93 Zstandard
            for e in entradas.iter().filter(|e| matches!(e.method, 12 | 14 | 93)) {
                let comp = &blob[e.data_off..e.data_off + e.csize];
                let dados = decodificar_zip_metodo_extra(&core, e.method, comp, e.usize_)?;
                if dados.len() != e.usize_ {
                    return Err(format!("entrada {:?} decodificou {} != {}", e.nome, dados.len(), e.usize_));
                }
                if core.crc32(&dados) != e.crc {
                    return Err(format!("CRC32 nao confere em {:?}", e.nome));
                }
                escrever(e, &dados)?;
                arquivos.push(e.nome.clone());
                total_escrito += dados.len() as u64;
                if args.progresso {
                    emitir_progresso_json("unzip", total_escrito, total_declarado);
                }
            }
            // método 8 (Deflate): CPU sequencial ou CUDA em lote (uma chamada)
            let idx8: Vec<usize> = entradas.iter().enumerate()
                .filter(|(_, e)| e.method == 8).map(|(i, _)| i).collect();
            if !idx8.is_empty() {
                let n8 = idx8.len();
                let total8: u64 = idx8.iter().map(|&i| entradas[i].usize_ as u64).sum();
                // inflate CUDA é 1 thread por stream: só compensa em lote com
                // muitas entradas pequenas (>=64 entradas, média <=64 KiB)
                let usar_batch = cuda.is_some() && n8 >= 64
                    && total8 <= (n8 as u64) * (64 * 1024);
                if usar_batch {
                    let g = cuda.as_ref().unwrap();
                    let mut coff: Vec<u32> = Vec::with_capacity(n8);
                    let mut clen: Vec<u32> = Vec::with_capacity(n8);
                    let mut ooff: Vec<u32> = Vec::with_capacity(n8);
                    let mut ocap: Vec<u32> = Vec::with_capacity(n8);
                    let mut acum: u64 = 0;
                    for &i in &idx8 {
                        let e = &entradas[i];
                        if e.data_off > u32::MAX as usize || e.csize > u32::MAX as usize
                            || e.usize_ as u64 > (u32::MAX as u64) - acum {
                            return Err("ZIP grande demais para inflate CUDA em lote (use --motor cpu)".to_string());
                        }
                        coff.push(e.data_off as u32);
                        clen.push(e.csize as u32);
                        ooff.push(acum as u32);
                        ocap.push(e.usize_ as u32);
                        acum += e.usize_ as u64;
                    }
                    let mut out_all = vec![0u8; acum.max(1) as usize];
                    let mut written = vec![0i32; n8];
                    g.inflate_batch(&blob, &coff, &clen, &mut out_all, &ooff, &ocap, &mut written)?;
                    usou_gpu = true;
                    for j in 0..n8 {
                        let e = &entradas[idx8[j]];
                        let w = written[j];
                        if w < 0 {
                            return Err(format!("inflate CUDA falhou na entrada {:?} (código {})", e.nome, w));
                        }
                        if w as usize != e.usize_ {
                            return Err(format!("entrada {:?} decodificou {} != {}", e.nome, w, e.usize_));
                        }
                        let ini8 = ooff[j] as usize;
                        let dados = &out_all[ini8..ini8 + e.usize_];
                        if core.crc32(dados) != e.crc { return Err(format!("CRC32 não confere em {:?}", e.nome)); }
                        escrever(e, dados)?;
                        arquivos.push(e.nome.clone());
                        total_escrito += dados.len() as u64;
                        if args.progresso {
                            emitir_progresso_json("unzip", total_escrito, total_declarado);
                        }
                    }
                } else {
                    for &i in &idx8 {
                        let e = &entradas[i];
                        let comp = &blob[e.data_off..e.data_off + e.csize];
                        let dados = core.deflate_decompress(comp, e.usize_ as u64, false)?;
                        if dados.len() != e.usize_ {
                            return Err(format!("entrada {:?} decodificou {} != {}", e.nome, dados.len(), e.usize_));
                        }
                        if core.crc32(&dados) != e.crc { return Err(format!("CRC32 não confere em {:?}", e.nome)); }
                        escrever(e, &dados)?;
                        arquivos.push(e.nome.clone());
                        total_escrito += dados.len() as u64;
                        if args.progresso {
                            emitir_progresso_json("unzip", total_escrito, total_declarado);
                        }
                    }
                }
            }
            let dt = t0.elapsed().as_secs_f64();
            let tempo_ms = dt * 1000.0;
            let mib_s = if dt > 0.0 { total_escrito as f64 / (1 << 20) as f64 / dt } else { 0.0 };
            let versao_core = match &cuda { Some(g) => g.versao(), None => core.versao() };
            let motor_txt = if usou_gpu { "nativo CUDA" } else { "nativo CPU" };
            let txt = format!(
                "{} -> {}/: {} arquivo(s), {} -> {} bytes ({:.1} MiB/s, {:.1} ms, {}, core {})",
                entrada, out_dir.display(), arquivos.len(), blob.len(), total_escrito, mib_s,
                tempo_ms, motor_txt, versao_core
            );
            let arqs_json: Vec<String> = arquivos.iter().map(|e| format!("\"{}\"", json_esc(e))).collect();
            let extra = format!(
                "\"entrada\": \"{}\", \"arquivos\": [{}], \"n_arquivos\": {}",
                json_esc(entrada), arqs_json.join(", "), arquivos.len()
            );
            let motor_json = if usou_gpu {
                format!("nativo_cuda_core_{versao_core}")
            } else {
                format!("nativo_cpu_core_{versao_core}")
            };
            emitir_final("unzip", blob.len(), total_escrito as usize, &out_dir.to_string_lossy(), 0.0,
                         mib_s, tempo_ms, &motor_json, &txt, args.json, &extra);
            Ok(())
        }

        "uncab" => {
            let entrada = &args.entradas[0];
            let blob = fs::read(entrada).map_err(|e| format!("erro lendo {entrada}: {e}"))?;
            let out_dir: PathBuf = match &args.saida {
                Some(s) => PathBuf::from(s),
                None => {
                    let p = Path::new(entrada);
                    let s = p.file_stem().and_then(|x| x.to_str()).unwrap_or("extraido");
                    PathBuf::from(s)
                }
            };
            fs::create_dir_all(&out_dir).map_err(|e| format!("erro criando {}: {e}", out_dir.display()))?;
            let t0 = Instant::now();
            let arquivos = extrair_cab(&core, &blob, &out_dir, limite_bytes, args.progresso)?;
            let total_escrito: u64 = arquivos.iter().map(|(_, s)| *s as u64).sum();
            let dt = t0.elapsed().as_secs_f64();
            let mib_s = if dt > 0.0 { total_escrito as f64 / (1<<20) as f64 / dt } else { 0.0 };
            let tempo_ms = dt * 1000.0;
            let txt = format!("{} -> {}/: {} arquivo(s), {} -> {} bytes ({:.1} MiB/s, {:.0} ms, cab NONE/MSZIP)",
                              entrada, out_dir.display(), arquivos.len(), blob.len(), total_escrito, mib_s, tempo_ms);
            let arqs_json: Vec<String> = arquivos.iter().map(|(e,_)| format!("\"{}\"", json_esc(e))).collect();
            let extra = format!("\"entrada\": \"{}\", \"arquivos\": [{}], \"n_arquivos\": {}",
                                json_esc(entrada), arqs_json.join(", "), arquivos.len());
            let motor_json = format!("nativo_cpu_core_{}", core.versao());
            emitir_final("uncab", blob.len(), total_escrito as usize, &out_dir.to_string_lossy(), 0.0,
                         mib_s, tempo_ms, &motor_json, &txt, args.json, &extra);
            Ok(())
        }
        "un7z" => {
            let entrada = &args.entradas[0];
            let out_dir: PathBuf = match &args.saida {
                Some(s) => PathBuf::from(s),
                None => {
                    let p = Path::new(entrada);
                    let s = p.file_stem().and_then(|x| x.to_str()).unwrap_or("extraido");
                    PathBuf::from(s)
                }
            };
            fs::create_dir_all(&out_dir).map_err(|e| format!("erro criando {}: {e}", out_dir.display()))?;
            let f = core.sete_z.ok_or_else(|| {
                "esta gpurar_core.dll não tem suporte a 7z (recompile o núcleo)".to_string()
            })?;
            let c_arq = CString::new(entrada.as_str()).map_err(|_| "caminho de entrada inválido".to_string())?;
            let c_out = CString::new(out_dir.to_string_lossy().as_bytes())
                .map_err(|_| "caminho de saída inválido".to_string())?;
            let t0 = Instant::now();
            let rc = unsafe { f(c_arq.as_ptr(), c_out.as_ptr(), args.limite_mib) };
            if rc != 0 {
                return Err(core.ultimo_erro());
            }
            let dt = t0.elapsed().as_secs_f64();
            let tempo_ms = dt * 1000.0;
            let (total_escrito, n_arqs) = medir_dir(&out_dir);
            let mib_s = if dt > 0.0 { total_escrito as f64 / (1 << 20) as f64 / dt } else { 0.0 };
            let tam_entrada = fs::metadata(entrada).map(|m| m.len()).unwrap_or(0);
            let txt = format!("{} -> {}/: {} arquivo(s), {} bytes ({:.1} MiB/s, {:.0} ms, 7z fase 1)",
                              entrada, out_dir.display(), n_arqs, total_escrito, mib_s, tempo_ms);
            let extra = format!("\"entrada\": \"{}\", \"n_arquivos\": {}", json_esc(entrada), n_arqs);
            let motor_json = format!("nativo_cpu_core_{}", core.versao());
            emitir_final("un7z", tam_entrada as usize, total_escrito as usize, &out_dir.to_string_lossy(), 0.0,
                         mib_s, tempo_ms, &motor_json, &txt, args.json, &extra);
            Ok(())
        }
        _ => Err("comando desconhecido".to_string()),
    }
}



fn medir_dir(dir: &Path) -> (u64, usize) {
    let mut total = 0u64;
    let mut n = 0usize;
    if let Ok(rd) = fs::read_dir(dir) {
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() {
                let (b, c) = medir_dir(&p);
                total += b;
                n += c;
            } else if let Ok(md) = e.metadata() {
                total += md.len();
                n += 1;
            }
        }
    }
    (total, n)
}

fn cab_u16(b: &[u8], off: usize) -> Result<u16, String> {
    if off + 2 > b.len() { return Err("CAB: truncado".to_string()); }
    Ok(u16::from_le_bytes([b[off], b[off+1]]))
}
fn cab_u32(b: &[u8], off: usize) -> Result<u32, String> {
    if off + 4 > b.len() { return Err("CAB: truncado".to_string()); }
    Ok(u32::from_le_bytes([b[off], b[off+1], b[off+2], b[off+3]]))
}

fn extrair_cab(core: &Core, blob: &[u8], out_dir: &Path, limite: u64, progresso: bool) -> Result<Vec<(String, usize)>, String> {
    if blob.len() < 36 || &blob[0..4] != b"MSCF" { return Err("CAB: assinatura MSCF ausente".to_string()); }
    let cb_cabinet = cab_u32(blob, 8)? as usize;
    let coff_files = cab_u32(blob, 16)? as usize;
    let ver_minor = blob[24];
    let ver_major = blob[25];
    let c_folders = cab_u16(blob, 26)? as usize;
    let c_files = cab_u16(blob, 28)? as usize;
    let flags = cab_u16(blob, 30)? as usize;
    if cb_cabinet > blob.len() || cb_cabinet < 36 { return Err("CAB: cbCabinet inválido".to_string()); }
    if ver_major != 1 { return Err(format!("CAB: versão não suportada {ver_major}.{ver_minor}")); }
    if (flags & 0x0003) != 0 { return Err("CAB: cabinet multi-volume (prev/next) não suportado".to_string()); }
    let mut off = 36usize;
    let mut cb_cf_folder = 0usize;
    let mut cb_cf_data = 0usize;
    if (flags & 0x0004) != 0 {
        if off + 4 > blob.len() { return Err("CAB: reserve truncado".to_string()); }
        let cb_cf_header = cab_u16(blob, off)? as usize;
        cb_cf_folder = blob[off+2] as usize;
        cb_cf_data = blob[off+3] as usize;
        off += 4;
        if off + cb_cf_header > blob.len() { return Err("CAB: reserve header truncado".to_string()); }
        off += cb_cf_header;
    }
    if coff_files > cb_cabinet { return Err("CAB: coffFiles fora do cabinet".to_string()); }
    // folders
    let mut folders: Vec<(usize, usize, u16)> = Vec::new();
    let mut foff = off;
    for _ in 0..c_folders {
        if foff + 8 + cb_cf_folder > blob.len() { return Err("CAB: pasta truncada".to_string()); }
        let coff_cab_start = cab_u32(blob, foff)? as usize;
        let nblocks = cab_u16(blob, foff + 4)? as usize;
        let type_compress = cab_u16(blob, foff + 6)?;
        foff += 8 + cb_cf_folder;
        let t = type_compress & 0x000F;
        match t {
            0 | 1 => {}
            2 => return Err("CAB: compressão Quantum não suportada".to_string()),
            3 => return Err("CAB: compressão LZX não suportada (Faixa B; apenas NONE/MSZIP)".to_string()),
            _ => return Err(format!("CAB: tipo de compressão desconhecido ({t})")),
        }
        if coff_cab_start > cb_cabinet { return Err("CAB: coffCabStart fora do cabinet".to_string()); }
        folders.push((coff_cab_start, nblocks, type_compress));
    }
    // files
    let mut files: Vec<(String, u32, u32, u16)> = Vec::new();
    let mut po = coff_files;
    for _ in 0..c_files {
        if po + 16 > blob.len() { return Err("CAB: arquivo truncado".to_string()); }
        let cb_file = cab_u32(blob, po)?;
        let uoff_folder_start = cab_u32(blob, po + 4)?;
        let i_folder = cab_u16(blob, po + 8)?;
        po += 16;
        let rel = blob.get(po..cb_cabinet).ok_or_else(|| "CAB: nome fora do cabinet".to_string())?;
        let Some(zpos) = rel.iter().position(|&x| x == 0) else { return Err("CAB: nome sem terminador".to_string()); };
        let name = String::from_utf8_lossy(&rel[..zpos]).to_string();
        po = po + zpos + 1;
        if (i_folder as usize) >= c_folders { return Err(format!("CAB: iFolder inválido ({i_folder})")); }
        if name.is_empty() { return Err("CAB: nome vazio".to_string()); }
        files.push((name, cb_file, uoff_folder_start, i_folder));
    }
    let mut total_decl: u64 = 0;
    for f in &files {
        total_decl += f.1 as u64;
        if total_decl > limite { return Err(format!("CAB: saída declarada excede o limite ({limite} bytes)")); }
    }
    // decode referenced folders
    let mut needed: Vec<usize> = files.iter().map(|f| f.3 as usize).collect();
    needed.sort();
    needed.dedup();
    let mut folder_out: std::collections::BTreeMap<usize, Vec<u8>> = std::collections::BTreeMap::new();
    let mut total_out: u64 = 0;
    for idx in needed {
        let (coff_cab_start, nblocks, type_compress) = folders[idx];
        let t = type_compress & 0x000F;
        let mut out: Vec<u8> = Vec::new();
        let mut boff = coff_cab_start;
        for _bi in 0..nblocks {
            if boff + 8 > blob.len() { return Err("CAB: CFDATA truncado".to_string()); }
            let cb_data = cab_u16(blob, boff + 4)? as usize;
            let cb_uncomp = cab_u16(blob, boff + 6)? as usize;
            boff += 8;
            if cb_uncomp > 32768 { return Err("CAB: cbUncomp inválido (>32768)".to_string()); }
            let total = boff + cb_data + cb_cf_data;
            if total > blob.len() || total > cb_cabinet { return Err("CAB: bloco CFDATA fora do cabinet".to_string()); }
            let payload = &blob[boff..boff+cb_data];
            boff = total;
            let chunk: Vec<u8> = match t {
                0 => {
                    if cb_data != cb_uncomp { return Err("CAB: bloco NONE com cbData!=cbUncomp".to_string()); }
                    payload.to_vec()
                }
                1 => {
                    if payload.len() < 2 || &payload[0..2] != b"CK" { return Err("CAB/MSZIP: assinatura CK ausente".to_string()); }
                    let dec = core.deflate_decompress(&payload[2..], cb_uncomp as u64, false)?;
                    if dec.len() != cb_uncomp { return Err(format!("CAB/MSZIP: tamanho descomprimido {} != esperado {cb_uncomp}", dec.len())); }
                    dec
                }
                _ => return Err("CAB: compressão não suportada".to_string()),
            };
            total_out += chunk.len() as u64;
            if total_out > limite { return Err(format!("CAB: saída excede o limite ({limite} bytes)")); }
            out.extend_from_slice(&chunk);
            if progresso { emitir_progresso_json("uncab", total_out, if total_decl>0{total_decl}else{total_out}); }
        }
        folder_out.insert(idx, out);
    }
    // extract files
    let mut result: Vec<(String, usize)> = Vec::new();
    let mut total_escrito: u64 = 0;
    for (name, size, uoff, ifolder) in &files {
        let data = folder_out.get(&(*ifolder as usize)).ok_or_else(|| "CAB: pasta ausente".to_string())?;
        let start = *uoff as usize;
        let end = start + (*size as usize);
        if end > data.len() { return Err(format!("CAB: arquivo fora da pasta: {name}")); }
        let nome_norm = name.replace('\\', "/");
        if nome_norm.starts_with('/') || nome_norm.contains(':') ||
            nome_norm.split('/').any(|seg| seg.is_empty() || seg == "." || seg == "..") {
            return Err(format!("caminho inseguro no CAB: {name:?}"));
        }
        let mut destino = out_dir.to_path_buf();
        for seg in nome_norm.split('/') { destino.push(seg); }
        if let Some(parent) = destino.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| format!("erro criando pasta: {e}"))?;
            }
        }
        fs::write(&destino, &data[start..end]).map_err(|e| format!("erro escrevendo {}: {e}", destino.display()))?;
        total_escrito += *size as u64;
        result.push((nome_norm, *size as usize));
    }
    if progresso { emitir_progresso_json("uncab", total_escrito, total_escrito); }
    Ok(result)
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
