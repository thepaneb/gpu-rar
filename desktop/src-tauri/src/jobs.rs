// Lógica pura de jobs do backend Tauri: localização da CLI nativa, montagem
// dos argumentos e execução síncrona (usada também nos testes unitários).
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::OnceLock;

static RESOURCE_DIR: OnceLock<PathBuf> = OnceLock::new();

/// Diretório de recursos do bundle Tauri (definido no setup do app).
pub fn definir_resource_dir(dir: PathBuf) {
    let _ = RESOURCE_DIR.set(dir);
}

#[cfg(windows)]
use std::os::windows::process::CommandExt;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct JobSpec {
    pub id: String,
    pub operacao: String,
    pub entradas: Vec<String>,
    pub saida: Option<String>,
    #[serde(default)]
    pub motor: Option<String>,
    #[serde(default)]
    pub parsing: Option<String>,
    #[serde(default)]
    pub podar: Option<i32>,
    #[serde(default)]
    pub iteracoes: Option<i32>,
    #[serde(default)]
    pub workers: Option<i32>,
    #[serde(default)]
    pub chunk_mib: Option<f64>,
    #[serde(default)]
    pub algoritmo: Option<i32>,
    #[serde(default)]
    pub nivel: Option<i32>,
    #[serde(default)]
    pub filtro: Option<String>,
    #[serde(default)]
    pub metodo: Option<String>,
    #[serde(default)]
    pub limite_mib: Option<u64>,
    #[serde(default)]
    pub formato: Option<String>,
    #[serde(default)]
    pub frame: Option<bool>,
    #[serde(default)]
    pub variante: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct EstadoApp {
    pub bin: String,
    pub versao: String,
    pub cuda_dll: bool,
    pub encontrado: bool,
    pub erro: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ResultadoJob {
    pub sucesso: bool,
    pub cancelado: bool,
    pub codigo: i32,
    pub stdout: String,
    pub stderr: String,
    pub resultado: Option<serde_json::Value>,
}

#[derive(Debug, Clone, Serialize)]
pub struct SaidaProcesso {
    pub codigo: i32,
    pub stdout: String,
    pub stderr: String,
}

pub fn nome_bin() -> &'static str {
    if cfg!(windows) { "gpurar-native.exe" } else { "gpurar-native" }
}

/// Procura a CLI nativa: $GPURAR_NATIVE_BIN, diretório do executável (e
/// subpastas native/resources), ancestrais (layout do repositório) e cwd.
pub fn localizar_bin() -> Result<PathBuf, String> {
    let nome = nome_bin();
    if let Ok(p) = std::env::var("GPURAR_NATIVE_BIN") {
        let pb = PathBuf::from(&p);
        if pb.is_file() {
            return Ok(pb);
        }
        return Err(format!("GPURAR_NATIVE_BIN aponta para arquivo inexistente: {p}"));
    }
    let mut candidatos: Vec<PathBuf> = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidatos.push(dir.join(nome));
            candidatos.push(dir.join("native").join(nome));
            candidatos.push(dir.join("resources").join("native").join(nome));
            candidatos.push(dir.join("resources").join(nome));
            let mut atual = dir.to_path_buf();
            for _ in 0..8 {
                if let Some(par) = atual.parent() {
                    atual = par.to_path_buf();
                    candidatos.push(atual.join("native").join(nome));
                    candidatos.push(atual.join(nome));
                } else {
                    break;
                }
            }
        }
    }
    if let Some(res) = RESOURCE_DIR.get() {
        candidatos.push(res.join(nome));
        candidatos.push(res.join("resources").join(nome));
        candidatos.push(res.join("native").join(nome));
        candidatos.push(res.join("resources").join("native").join(nome));
    }
    if let Ok(cwd) = std::env::current_dir() {
        candidatos.push(cwd.join("native").join(nome));
        candidatos.push(cwd.join(nome));
    }
    for c in &candidatos {
        if c.is_file() {
            return Ok(c.clone());
        }
    }
    Err(format!(
        "CLI nativa '{}' não encontrada; compile com tools/build_cli_rust.ps1 (Windows) ou tools/build_native_unix.sh (Unix) ou defina GPURAR_NATIVE_BIN",
        nome
    ))
}

pub fn cuda_dll_presente(bin: &Path) -> bool {
    let arq = if cfg!(windows) {
        "gpurar_cuda.dll"
    } else if cfg!(target_os = "macos") {
        "gpurar_cuda.dylib"
    } else {
        "gpurar_cuda.so"
    };
    let dir = bin.parent().unwrap_or_else(|| Path::new("."));
    let mut cands = vec![
        dir.join(arq),
        dir.join("native").join(arq),
        dir.join("resources").join(arq),
        dir.join("resources").join("native").join(arq),
        dir.join("..").join("native").join(arq),
    ];
    if let Some(res) = RESOURCE_DIR.get() {
        cands.push(res.join(arq));
        cands.push(res.join("resources").join(arq));
        cands.push(res.join("native").join(arq));
    }
    cands.iter().any(|p| p.is_file())
}

fn texto_motor(m: &str) -> Result<&str, String> {
    match m {
        "auto" | "cpu" | "cuda" => Ok(m),
        outro => Err(format!("motor inválido: {outro}")),
    }
}

fn formato_valido(f: &str) -> bool {
    matches!(f,
        "auto" | "tar" | "gzip" | "gz" | "bzip2" | "bz2" | "xz" | "lzma" | "zstd" | "zst" |
        "brotli" | "br" | "lz4" | "lzfse" | "z" | "zpaq" | "lzh" | "lha")
}

/// Converte um JobSpec nos argumentos da CLI nativa (sem o caminho do exe).
pub fn montar_args(job: &JobSpec) -> Result<Vec<String>, String> {
    let motor = texto_motor(job.motor.as_deref().unwrap_or("auto"))?;
    let parsing = job.parsing.as_deref().unwrap_or("guloso");
    if parsing != "guloso" && parsing != "otimo" {
        return Err(format!("parsing inválido: {parsing}"));
    }
    let podar = job.podar.unwrap_or(3);
    let iteracoes = job.iteracoes.unwrap_or(3);
    let workers = job.workers.unwrap_or(0);
    let chunk = job.chunk_mib.unwrap_or(1.0);
    let algoritmo = job.algoritmo.unwrap_or(2);
    let nivel = job.nivel.unwrap_or(0);
    let filtro = job.filtro.as_deref().unwrap_or("none");
    let metodo = job.metodo.as_deref().unwrap_or("auto");
    let limite = job.limite_mib.unwrap_or(1024);
    let formato = job.formato.as_deref().unwrap_or("auto").trim().to_ascii_lowercase();
    let frame = job.frame.unwrap_or(false);
    if podar < 0 {
        return Err("podar deve ser >= 0".into());
    }
    if iteracoes < 1 {
        return Err("iteracoes deve ser >= 1".into());
    }
    if workers < 0 {
        return Err("workers deve ser >= 0".into());
    }
    if !(chunk > 0.0) || chunk > 16.0 {
        return Err("chunk MiB deve estar entre 0 e 16".into());
    }
    if !(1..=30).contains(&algoritmo) {
        return Err("algoritmo deve ser um ID implementado (1..30)".into());
    }
    if nivel < 0 {
        return Err("nivel deve ser >= 0".into());
    }
    if !matches!(filtro, "none" | "delta" | "bcj" | "shuffle") {
        return Err(format!("filtro invalido: {filtro}"));
    }
    if !matches!(metodo, "auto" | "deflate" | "stored") {
        return Err(format!("método ZIP inválido: {metodo}"));
    }
    if limite == 0 {
        return Err("limite MiB deve ser >= 1".into());
    }
    if !formato_valido(&formato) {
        return Err(format!("formato inválido: {formato}"));
    }
    if frame && !matches!(job.operacao.as_str(), "codec_compress" | "codec_decompress") {
        return Err("frame só pode ser usado com operações codec".into());
    }
    if frame && job.operacao == "codec_compress" && filtro != "none" {
        return Err("frame não aceita filtro".into());
    }
    if job.entradas.is_empty() {
        return Err("nenhum arquivo de entrada informado".into());
    }
    let mut a: Vec<String> = Vec::new();
    let saida = job.saida.clone().unwrap_or_default();
    let push_saida = |a: &mut Vec<String>, flag: &str| {
        if !saida.is_empty() {
            a.push(flag.to_string());
            a.push(saida.clone());
        }
    };
    match job.operacao.as_str() {
        "gpurar_compress" => {
            if job.entradas.len() != 1 {
                return Err("compress .gpurar aceita apenas um arquivo".into());
            }
            a.push("compress".into());
            a.push(job.entradas[0].clone());
            push_saida(&mut a, "-o");
            a.extend(["--motor".into(), motor.into(), "--algoritmo".into(), algoritmo.to_string(),
                       "--nivel".into(), nivel.to_string(), "--filtro".into(), filtro.into(),
                       "--chunk-mib".into(), chunk.to_string()]);
        }
        "gpurar_decompress" => {
            if job.entradas.len() != 1 {
                return Err("decompress .gpurar aceita apenas um arquivo".into());
            }
            a.push("decompress".into());
            a.push(job.entradas[0].clone());
            push_saida(&mut a, "-o");
            a.extend(["--motor".into(), motor.into(), "--limite-mib".into(), limite.to_string()]);
        }
        "deflate_compress" => {
            if job.entradas.len() != 1 {
                return Err("deflate aceita apenas um arquivo".into());
            }
            a.push("deflate".into());
            a.push(job.entradas[0].clone());
            push_saida(&mut a, "-o");
            a.extend(["--motor".into(), motor.into(), "--parsing".into(), parsing.into(),
                       "--podar".into(), podar.to_string(), "--iteracoes".into(),
                       iteracoes.to_string(), "--workers".into(), workers.to_string(),
                       "--chunk-mib".into(), chunk.to_string()]);
        }
        "deflate_decompress" => {
            if job.entradas.len() != 1 {
                return Err("inflate aceita apenas um arquivo".into());
            }
            // inflate em stream única é sempre CPU na CLI nativa
            let m = if motor == "cuda" { "cpu" } else { motor };
            a.push("inflate".into());
            a.push(job.entradas[0].clone());
            push_saida(&mut a, "-o");
            a.extend(["--motor".into(), m.into(), "--limite-mib".into(), limite.to_string()]);
        }
        "zip" => {
            a.push("zip".into());
            a.extend(job.entradas.iter().cloned());
            push_saida(&mut a, "-o");
            a.extend(["--metodo".into(), metodo.into(), "--motor".into(), motor.into(),
                       "--parsing".into(), parsing.into(), "--podar".into(), podar.to_string(),
                       "--iteracoes".into(), iteracoes.to_string(), "--workers".into(),
                       workers.to_string(), "--chunk-mib".into(), chunk.to_string()]);
        }
        "unzip" => {
            if job.entradas.len() != 1 {
                return Err("unzip aceita apenas um arquivo .zip".into());
            }
            a.push("unzip".into());
            a.push(job.entradas[0].clone());
            push_saida(&mut a, "-o");
            a.extend(["--motor".into(), motor.into(), "--limite-mib".into(), limite.to_string()]);
        }
        "codec_compress" | "codec_decompress" => {
            if job.entradas.len() != 1 {
                return Err("codec aceita apenas um arquivo".into());
            }
            if algoritmo < 3 || algoritmo == 11 {
                return Err("codec requer algoritmo implementado >= 3 (veja 'codecs')".into());
            }
            let acao = if job.operacao == "codec_compress" { "compress" } else { "decompress" };
            a.push("codec".into());
            a.push(acao.into());
            a.push(job.entradas[0].clone());
            push_saida(&mut a, "-o");
            a.extend(["--algoritmo".into(), algoritmo.to_string(),
                      "--nivel".into(), nivel.to_string()]);
            if frame {
                a.push("--frame".into());
            } else if acao == "compress" {
                a.extend(["--filtro".into(), filtro.into()]);
            }
            if acao == "decompress" {
                a.extend(["--limite-mib".into(), limite.to_string()]);
            }
        }
        "container_compress" | "container_decompress" => {
            if job.entradas.len() != 1 {
                return Err("container aceita apenas um arquivo".into());
            }
            let acao = if job.operacao == "container_compress" { "compress" } else { "decompress" };
            a.push("container".into());
            a.push(acao.into());
            a.push(job.entradas[0].clone());
            push_saida(&mut a, "-o");
            a.extend(["--formato".into(), formato.clone()]);
            if acao == "compress" {
                a.extend(["--nivel".into(), nivel.to_string()]);
            } else {
                a.extend(["--limite-mib".into(), limite.to_string()]);
            }
        }
        "tar" => {
            a.push("tar".into());
            a.extend(job.entradas.iter().cloned());
            push_saida(&mut a, "-o");
            a.extend(["--formato".into(), formato.clone(),
                      "--nivel".into(), nivel.to_string()]);
        }
        "untar" => {
            if job.entradas.len() != 1 {
                return Err("untar aceita apenas um arquivo tar".into());
            }
            a.push("untar".into());
            a.push(job.entradas[0].clone());
            push_saida(&mut a, "-o");
            a.extend(["--formato".into(), formato.clone(),
                      "--limite-mib".into(), limite.to_string()]);
        }
        "uncab" => {
            if job.entradas.len() != 1 {
                return Err("uncab aceita apenas um arquivo .cab".into());
            }
            a.push("uncab".into());
            a.push(job.entradas[0].clone());
            push_saida(&mut a, "-o");
            a.extend(["--limite-mib".into(), limite.to_string()]);
        }
        "un7z" => {
            if job.entradas.len() != 1 {
                return Err("un7z aceita apenas um arquivo .7z".into());
            }
            a.push("un7z".into());
            a.push(job.entradas[0].clone());
            push_saida(&mut a, "-o");
            a.extend(["--limite-mib".into(), limite.to_string()]);
        }
        "neural_compress" => {
            if job.entradas.len() != 1 {
                return Err("neural aceita apenas um arquivo".into());
            }
            a.extend(["neural".into(), "compress".into(), job.entradas[0].clone()]);
            push_saida(&mut a, "-o");
            if let Some(v) = &job.variante {
                a.extend(["--variante".into(), v.clone()]);
            }
        }
        "neural_decompress" => {
            if job.entradas.len() != 1 {
                return Err("neural aceita apenas um arquivo".into());
            }
            a.extend(["neural".into(), "decompress".into(), job.entradas[0].clone()]);
            push_saida(&mut a, "-o");
            a.extend(["--limite-mib".into(), limite.to_string()]);
        }
        outra => return Err(format!("operação desconhecida: {outra}")),
    }
    // o backend lê os eventos JSON de progresso no stderr e repassa por evento
    // Tauri (barra por chunk/entrada na GUI); stdout continua só com o resultado
    a.push("--progresso".into());
    a.push("--json".into());
    Ok(a)
}

/// Executa a CLI nativa de forma síncrona (usado nos testes e como fallback).
pub fn rodar_processo(bin: &Path, args: &[String]) -> Result<SaidaProcesso, String> {
    let mut cmd = Command::new(bin);
    cmd.args(args).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);
    let saida = cmd.output().map_err(|e| format!("falha ao executar {}: {e}", bin.display()))?;
    Ok(SaidaProcesso {
        codigo: saida.status.code().unwrap_or(-1),
        stdout: String::from_utf8_lossy(&saida.stdout).to_string(),
        stderr: String::from_utf8_lossy(&saida.stderr).to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn job(op: &str, entradas: Vec<&str>) -> JobSpec {
        JobSpec {
            id: "t".into(),
            operacao: op.into(),
            entradas: entradas.into_iter().map(String::from).collect(),
            saida: Some("saida.bin".into()),
            motor: None, parsing: None, podar: None, iteracoes: None, workers: None,
            chunk_mib: None, algoritmo: None, nivel: None, filtro: None,
            metodo: None, limite_mib: None, formato: None, frame: None, variante: None,
        }
    }

    #[test]
    fn monta_args_de_todas_as_operacoes() {
        let a = montar_args(&job("gpurar_compress", vec!["in.bin"])).unwrap();
        assert_eq!(a[0], "compress");
        assert!(a.contains(&"--motor".to_string()) && a.last().unwrap() == "--json");
        let a = montar_args(&job("gpurar_decompress", vec!["in.gpurar"])).unwrap();
        assert_eq!(a[0], "decompress");
        let a = montar_args(&job("deflate_compress", vec!["in.bin"])).unwrap();
        assert_eq!(a[0], "deflate");
        assert!(a.contains(&"--parsing".to_string()) && a.contains(&"--iteracoes".to_string()));
        let a = montar_args(&job("deflate_decompress", vec!["in.deflate"])).unwrap();
        assert_eq!(a[0], "inflate");
        let a = montar_args(&job("zip", vec!["a.txt", "b.txt"])).unwrap();
        assert_eq!(a[0], "zip");
        assert_eq!(a.iter().filter(|x| *x == "a.txt" || *x == "b.txt").count(), 2);
        let a = montar_args(&job("unzip", vec!["a.zip"])).unwrap();
        assert_eq!(a[0], "unzip");
        let mut j = job("codec_compress", vec!["in.bin"]);
        j.algoritmo = Some(17); j.nivel = Some(3); j.filtro = Some("delta".into());
        let a = montar_args(&j).unwrap();
        assert_eq!(&a[..3], &["codec", "compress", "in.bin"]);
        assert!(a.contains(&"--algoritmo".to_string()) && a.contains(&"17".to_string()));
        assert!(a.contains(&"--filtro".to_string()) && a.contains(&"delta".to_string()));
        assert!(!a.contains(&"--frame".to_string()));
        let mut j = job("codec_compress", vec!["in.bin"]);
        j.algoritmo = Some(3); j.frame = Some(true);
        let a = montar_args(&j).unwrap();
        assert!(a.contains(&"--frame".to_string()) && !a.contains(&"--filtro".to_string()));
        let mut j = job("codec_decompress", vec!["in.frame"]);
        j.algoritmo = Some(4); j.frame = Some(true); j.limite_mib = Some(64);
        let a = montar_args(&j).unwrap();
        assert_eq!(&a[..3], &["codec", "decompress", "in.frame"]);
        assert!(a.contains(&"--limite-mib".to_string()) && a.contains(&"64".to_string()));
        let mut j = job("container_compress", vec!["in.bin"]);
        j.formato = Some("zstd".into()); j.nivel = Some(3);
        let a = montar_args(&j).unwrap();
        assert_eq!(&a[..3], &["container", "compress", "in.bin"]);
        assert!(a.contains(&"--formato".to_string()) && a.contains(&"zstd".to_string()));
        let mut j = job("container_decompress", vec!["in.zst"]);
        j.limite_mib = Some(128);
        let a = montar_args(&j).unwrap();
        assert_eq!(&a[..3], &["container", "decompress", "in.zst"]);
        assert!(a.contains(&"auto".to_string()) && a.contains(&"--limite-mib".to_string()));
        let mut j = job("tar", vec!["a.txt", "b.txt"]);
        j.formato = Some("gzip".into());
        let a = montar_args(&j).unwrap();
        assert_eq!(a[0], "tar");
        assert!(a.contains(&"--formato".to_string()) && a.contains(&"gzip".to_string()));
        let mut j = job("untar", vec!["a.tar.zst"]);
        j.formato = Some("zstd".into());
        let a = montar_args(&j).unwrap();
        assert_eq!(a[0], "untar");
        assert!(a.contains(&"zstd".to_string()) && a.contains(&"--limite-mib".to_string()));
    }

    #[test]
    fn rejeita_parametros_invalidos() {
        let mut j = job("deflate_compress", vec!["a.bin"]);
        j.podar = Some(-1);
        assert!(montar_args(&j).is_err());
        let mut j = job("deflate_compress", vec!["a.bin"]);
        j.iteracoes = Some(0);
        assert!(montar_args(&j).is_err());
        let mut j = job("gpurar_compress", vec!["a.bin"]);
        j.motor = Some("quantico".into());
        assert!(montar_args(&j).is_err());
        let mut j = job("zip", vec!["a.bin"]);
        j.metodo = Some("bzip".into());
        assert!(montar_args(&j).is_err());
        assert!(montar_args(&job("invalida", vec!["a.bin"])).is_err());
        assert!(montar_args(&job("zip", vec![])).is_err());
        let mut j = job("gpurar_compress", vec!["a.bin"]);
        j.algoritmo = Some(3);
        j.nivel = Some(0);
        j.filtro = Some("delta".into());
        let a = montar_args(&j).unwrap();
        assert!(a.contains(&"--algoritmo".to_string()) && a.contains(&"3".to_string()));
        assert!(a.contains(&"--nivel".to_string()) && a.contains(&"--filtro".to_string()));
        let mut j = job("gpurar_compress", vec!["a.bin"]);
        j.algoritmo = Some(31);
        assert!(montar_args(&j).is_err());
        let mut j = job("gpurar_compress", vec!["a.bin"]);
        j.filtro = Some("invalido".into());
        assert!(montar_args(&j).is_err());
        let mut j = job("codec_compress", vec!["a.bin"]);
        j.algoritmo = Some(2);
        assert!(montar_args(&j).is_err());
        let mut j = job("codec_compress", vec!["a.bin"]);
        j.algoritmo = Some(17);
        j.frame = Some(true);
        j.filtro = Some("delta".into());
        assert!(montar_args(&j).is_err());
        let mut j = job("container_compress", vec!["a.bin"]);
        j.formato = Some("xpto".into());
        assert!(montar_args(&j).is_err());
        let mut j = job("container_compress", vec!["a.bin"]);
        j.frame = Some(true);
        assert!(montar_args(&j).is_err());
    }

    #[test]
    fn executa_cli_nativa_se_disponivel() {
        let bin = match localizar_bin() {
            Ok(b) => b,
            Err(_) => return, // CI sem CLI compilada
        };
        let mut j = job("deflate_compress", vec!["in.bin"]);
        j.motor = Some("cpu".into());
        j.parsing = Some("otimo".into());
        j.iteracoes = Some(2);
        assert!(montar_args(&j).is_ok());
        // --version funciona
        let r = rodar_processo(&bin, &["--version".to_string()]).unwrap();
        assert_eq!(r.codigo, 0);
        assert!(r.stdout.contains("gpurar-native"));
        // round-trip .gpurar via CLI
        let stamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("gpurar_desktop_test_{stamp}"));
        fs::create_dir_all(&dir).unwrap();
        let entrada = dir.join("in.bin");
        let comp = dir.join("in.gpurar");
        let out = dir.join("out.bin");
        fs::write(&entrada, b"gpu-rar desktop teste 123 123 123 repeticao\n".repeat(200)).unwrap();
        let jc = JobSpec {
            id: "c".into(), operacao: "gpurar_compress".into(),
            entradas: vec![entrada.to_string_lossy().to_string()],
            saida: Some(comp.to_string_lossy().to_string()),
            motor: Some("cpu".into()), parsing: None, podar: None, iteracoes: None,
            workers: None, chunk_mib: Some(1.0), algoritmo: Some(2), nivel: None,
            filtro: None, metodo: None, limite_mib: None, formato: None, frame: None,
            variante: None,
        };
        let args = montar_args(&jc).unwrap();
        let r = rodar_processo(&bin, &args).unwrap();
        assert_eq!(r.codigo, 0, "stdout={} stderr={}", r.stdout, r.stderr);
        let v: serde_json::Value = serde_json::from_str(r.stdout.lines().last().unwrap()).unwrap();
        assert_eq!(v["ok"], true);
        let jd = JobSpec {
            id: "d".into(), operacao: "gpurar_decompress".into(),
            entradas: vec![comp.to_string_lossy().to_string()],
            saida: Some(out.to_string_lossy().to_string()),
            motor: Some("cpu".into()), parsing: None, podar: None, iteracoes: None,
            workers: None, chunk_mib: None, algoritmo: None, nivel: None,
            filtro: None, metodo: None, limite_mib: Some(1024), formato: None, frame: None,
            variante: None,
        };
        let r = rodar_processo(&bin, &montar_args(&jd).unwrap()).unwrap();
        assert_eq!(r.codigo, 0, "stdout={} stderr={}", r.stdout, r.stderr);
        assert_eq!(fs::read(&entrada).unwrap(), fs::read(&out).unwrap());
        // codec (frame LZ4), container (zstd) e tar/untar (gzip) via CLI nativa
        let mut jc = job("codec_compress", vec![&entrada.to_string_lossy()]);
        jc.algoritmo = Some(3); jc.frame = Some(true);
        jc.saida = Some(dir.join("in.frame").to_string_lossy().to_string());
        let r = rodar_processo(&bin, &montar_args(&jc).unwrap()).unwrap();
        assert_eq!(r.codigo, 0, "stdout={} stderr={}", r.stdout, r.stderr);
        let mut jd = job("codec_decompress", vec![&dir.join("in.frame").to_string_lossy()]);
        jd.algoritmo = Some(3); jd.frame = Some(true);
        jd.saida = Some(dir.join("frame.out").to_string_lossy().to_string());
        let r = rodar_processo(&bin, &montar_args(&jd).unwrap()).unwrap();
        assert_eq!(r.codigo, 0, "stdout={} stderr={}", r.stdout, r.stderr);
        assert_eq!(fs::read(&entrada).unwrap(), fs::read(dir.join("frame.out")).unwrap());
        let mut jcont = job("container_compress", vec![&entrada.to_string_lossy()]);
        jcont.formato = Some("zstd".into()); jcont.nivel = Some(3);
        jcont.saida = Some(dir.join("in.zst").to_string_lossy().to_string());
        let r = rodar_processo(&bin, &montar_args(&jcont).unwrap()).unwrap();
        assert_eq!(r.codigo, 0, "stdout={} stderr={}", r.stdout, r.stderr);
        let mut jcontd = job("container_decompress", vec![&dir.join("in.zst").to_string_lossy()]);
        jcontd.saida = Some(dir.join("cont.out").to_string_lossy().to_string());
        let r = rodar_processo(&bin, &montar_args(&jcontd).unwrap()).unwrap();
        assert_eq!(r.codigo, 0, "stdout={} stderr={}", r.stdout, r.stderr);
        assert_eq!(fs::read(&entrada).unwrap(), fs::read(dir.join("cont.out")).unwrap());
        let mut jtar = job("tar", vec![&entrada.to_string_lossy()]);
        jtar.formato = Some("gzip".into());
        jtar.saida = Some(dir.join("a.tar.gz").to_string_lossy().to_string());
        let r = rodar_processo(&bin, &montar_args(&jtar).unwrap()).unwrap();
        assert_eq!(r.codigo, 0, "stdout={} stderr={}", r.stdout, r.stderr);
        let total_untar = dir.join("untar_dir");
        let mut juntar = job("untar", vec![&dir.join("a.tar.gz").to_string_lossy()]);
        juntar.formato = Some("auto".into());
        juntar.saida = Some(total_untar.to_string_lossy().to_string());
        let r = rodar_processo(&bin, &montar_args(&juntar).unwrap()).unwrap();
        assert_eq!(r.codigo, 0, "stdout={} stderr={}", r.stdout, r.stderr);
        assert!(total_untar.join("in.bin").is_file());
        let _ = fs::remove_dir_all(&dir);
    }
}
