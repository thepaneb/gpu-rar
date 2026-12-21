// gpu-rar desktop — GUI de produto em Tauri v2 (Rust + WebView2/WebKit).
//
// O backend Rust fala diretamente com a CLI nativa `gpurar-native` (sem
// Python/torch): monta os argumentos (jobs.rs), executa em processo filho,
// devolve o JSON do resultado, suporta cancelamento (kill do processo) e
// expõe comandos de diálogo (rfd) para o frontend HTML/CSS/JS em ../ui.
// A janela principal tem bandeja do sistema (mostrar/ocultar/sair) e o
// fechamento por X esconde a janela para a bandeja.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod jobs;

use jobs::{EstadoApp, JobSpec, ResultadoJob};
use serde::Serialize;
use std::io::BufRead;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};
use tauri::menu::{MenuBuilder, MenuItemBuilder};
use tauri::tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent};
use tauri::{Emitter, Manager, State};

#[cfg(windows)]
use std::os::windows::process::CommandExt;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

/// Estado da execução atual (a fila é sequencial: um job por vez).
#[derive(Default)]
pub struct EstadoExecucao {
    job_ativo: Mutex<Option<String>>,
    filho: Mutex<Option<Child>>,
    cancelado: AtomicBool,
}

fn limpar_estado(est: &EstadoExecucao) {
    if let Ok(mut g) = est.job_ativo.lock() {
        *g = None;
    }
    if let Ok(mut g) = est.filho.lock() {
        *g = None;
    }
}

#[derive(Clone, Serialize)]
struct EventoProgresso {
    id: String,
    feito: u64,
    total: u64,
    pct: u64,
}

fn executar_bloqueante(
    app: tauri::AppHandle,
    bin: &std::path::Path,
    args: &[String],
    job_id: &str,
    est: &EstadoExecucao,
) -> Result<ResultadoJob, String> {
    {
        let mut ativo = est.job_ativo.lock().map_err(|_| "estado travado".to_string())?;
        if ativo.is_some() {
            return Err("já existe uma tarefa em execução".into());
        }
        *ativo = Some(job_id.to_string());
    }
    est.cancelado.store(false, Ordering::SeqCst);

    let mut cmd = Command::new(bin);
    cmd.args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let mut filho = match cmd.spawn() {
        Ok(f) => f,
        Err(e) => {
            limpar_estado(est);
            return Err(format!("falha ao iniciar {}: {e}", bin.display()));
        }
    };
    let mut stdout_pipe = filho.stdout.take();
    let mut stderr_pipe = filho.stderr.take();
    let leitor_out = thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(mut p) = stdout_pipe.take() {
            use std::io::Read;
            let _ = p.read_to_end(&mut buf);
        }
        buf
    });
    let id_evento = job_id.to_string();
    let app_evento = app.clone();
    let leitor_err = thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(p) = stderr_pipe.take() {
            let mut leitor = std::io::BufReader::new(p);
            let mut linha = String::new();
            loop {
                linha.clear();
                match leitor.read_line(&mut linha) {
                    Ok(0) => break,
                    Ok(_) => {
                        buf.extend_from_slice(linha.as_bytes());
                        let t = linha.trim();
                        if t.starts_with('{') && t.contains("\"evento\":\"progresso\"") {
                            if let Ok(v) = serde_json::from_str::<serde_json::Value>(t) {
                                if v.get("evento").and_then(|e| e.as_str()) == Some("progresso") {
                                    let _ = app_evento.emit(
                                        "job-progresso",
                                        EventoProgresso {
                                            id: id_evento.clone(),
                                            feito: v.get("feito").and_then(|x| x.as_u64()).unwrap_or(0),
                                            total: v.get("total").and_then(|x| x.as_u64()).unwrap_or(0),
                                            pct: v.get("pct").and_then(|x| x.as_u64()).unwrap_or(0),
                                        },
                                    );
                                }
                            }
                        }
                    }
                    Err(_) => break,
                }
            }
        }
        buf
    });
    *est.filho.lock().map_err(|_| "estado travado".to_string())? = Some(filho);

    // aguarda o término em polling curto para permitir cancelamento por kill
    let codigo: i32;
    loop {
        let mut finalizado: Option<i32> = None;
        {
            let mut guard = est.filho.lock().map_err(|_| "estado travado".to_string())?;
            if let Some(f) = guard.as_mut() {
                match f.try_wait() {
                    Ok(Some(status)) => {
                        finalizado = Some(status.code().unwrap_or(-1));
                        *guard = None;
                    }
                    Ok(None) => {}
                    Err(_) => {
                        finalizado = Some(-1);
                        *guard = None;
                    }
                }
            } else {
                finalizado = Some(-1);
            }
        }
        if let Some(c) = finalizado {
            codigo = c;
            break;
        }
        thread::sleep(Duration::from_millis(35));
    }
    let cancelado = est.cancelado.load(Ordering::SeqCst);
    let out_b = leitor_out.join().unwrap_or_default();
    let err_b = leitor_err.join().unwrap_or_default();
    limpar_estado(est);
    let stdout = String::from_utf8_lossy(&out_b).to_string();
    let stderr = String::from_utf8_lossy(&err_b).to_string();
    let resultado = stdout
        .lines()
        .rev()
        .find(|l| !l.trim().is_empty())
        .and_then(|l| serde_json::from_str::<serde_json::Value>(l).ok());
    Ok(ResultadoJob {
        sucesso: codigo == 0 && !cancelado,
        cancelado,
        codigo,
        stdout,
        stderr,
        resultado,
    })
}

#[tauri::command]
async fn executar_job(
    app: tauri::AppHandle,
    estado: State<'_, Arc<EstadoExecucao>>,
    job: JobSpec,
) -> Result<ResultadoJob, String> {
    let bin = jobs::localizar_bin()?;
    let args = jobs::montar_args(&job)?;
    let est = estado.inner().clone();
    let id = job.id.clone();
    tauri::async_runtime::spawn_blocking(move || {
        executar_bloqueante(app, &bin, &args, &id, &est)
    })
    .await
    .map_err(|e| format!("falha interna ao aguardar a tarefa: {e}"))?
}

#[tauri::command]
fn cancelar_execucao(estado: State<'_, Arc<EstadoExecucao>>) -> bool {
    estado.cancelado.store(true, Ordering::SeqCst);
    let mut matou = false;
    if let Ok(mut guard) = estado.filho.lock() {
        if let Some(f) = guard.as_mut() {
            matou = f.kill().is_ok();
        }
    }
    matou
}

#[tauri::command]
fn estado_app() -> EstadoApp {
    match jobs::localizar_bin() {
        Ok(bin) => {
            let r = jobs::rodar_processo(&bin, &["--version".to_string()]);
            let versao = match r {
                Ok(s) if s.codigo == 0 => s.stdout.trim().to_string(),
                Ok(s) => format!("erro: {}", s.stderr.trim()),
                Err(e) => format!("erro: {e}"),
            };
            EstadoApp {
                bin: bin.to_string_lossy().to_string(),
                versao,
                cuda_dll: jobs::cuda_dll_presente(&bin),
                encontrado: true,
                erro: None,
            }
        }
        Err(e) => EstadoApp {
            bin: String::new(),
            versao: String::new(),
            cuda_dll: false,
            encontrado: false,
            erro: Some(e),
        },
    }
}

#[tauri::command]
fn escolher_arquivos() -> Vec<String> {
    rfd::FileDialog::new()
        .pick_files()
        .map(|v| v.into_iter().map(|p| p.to_string_lossy().to_string()).collect())
        .unwrap_or_default()
}

#[tauri::command]
fn escolher_pasta() -> Option<String> {
    rfd::FileDialog::new()
        .pick_folder()
        .map(|p| p.to_string_lossy().to_string())
}

#[tauri::command]
fn escolher_salvar(nome_sugerido: Option<String>) -> Option<String> {
    let mut d = rfd::FileDialog::new();
    if let Some(n) = nome_sugerido {
        if !n.is_empty() {
            d = d.set_file_name(n);
        }
    }
    d.save_file().map(|p| p.to_string_lossy().to_string())
}

fn mostrar_janela(app: &tauri::AppHandle) {
    if let Some(w) = app.get_webview_window("main") {
        let _ = w.show();
        let _ = w.unminimize();
        let _ = w.set_focus();
    }
}

fn main() {
    let t0 = Instant::now();
    let estado = Arc::new(EstadoExecucao::default());
    let app = tauri::Builder::default()
        .manage(estado)
        .invoke_handler(tauri::generate_handler![
            executar_job,
            cancelar_execucao,
            estado_app,
            escolher_arquivos,
            escolher_pasta,
            escolher_salvar,
        ])
        .setup(move |app| {
            if let Ok(res) = app.path().resource_dir() {
                jobs::definir_resource_dir(res);
            }
            if let Ok(destino) = std::env::var("GPURAR_STARTUP_LOG") {
                let _ = std::fs::write(&destino, format!("{}", t0.elapsed().as_millis()));
            }
            // bandeja do sistema (menu Mostrar/Sair + clique esquerdo mostra janela)
            if let Some(icone) = app.default_window_icon().cloned() {
                let mostrar = MenuItemBuilder::with_id("mostrar", "Mostrar janela").build(app)?;
                let sair = MenuItemBuilder::with_id("sair", "Sair").build(app)?;
                let menu = MenuBuilder::new(app).items(&[&mostrar, &sair]).build()?;
                let _bandeja = TrayIconBuilder::with_id("principal")
                    .icon(icone)
                    .tooltip("gpu-rar")
                    .menu(&menu)
                    .show_menu_on_left_click(false)
                    .on_menu_event(|app, evento| match evento.id.as_ref() {
                        "mostrar" => mostrar_janela(app),
                        "sair" => app.exit(0),
                        _ => {}
                    })
                    .on_tray_icon_event(|tray, evento| {
                        if let TrayIconEvent::Click {
                            button: MouseButton::Left,
                            button_state: MouseButtonState::Up,
                            ..
                        } = evento
                        {
                            mostrar_janela(tray.app_handle());
                        }
                    })
                    .build(app)?;
            }
            Ok(())
        })
        .on_window_event(|janela, evento| {
            // fechar (X) esconde para a bandeja; sair pelo menu da bandeja
            if let tauri::WindowEvent::CloseRequested { api, .. } = evento {
                api.prevent_close();
                let _ = janela.hide();
            }
        })
        .run(tauri::generate_context!());
    if let Err(e) = app {
        eprintln!("erro ao iniciar gpu-rar desktop: {e}");
        std::process::exit(1);
    }
}
