"""Testes de extração CAB (MS-CAB): NONE/MSZIP, erros e limites."""
from __future__ import annotations
import io, os, struct, subprocess, sys, tempfile, zlib
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from gpurar import cab, ops  # noqa: E402

falhas = 0
def checa(cond: bool, nome: str) -> None:
    global falhas
    if cond:
        print(f"  OK  {nome}")
    else:
        falhas += 1
        print(f"  FALHOU {nome}")


def _cab(files, tcomp=0, flags=0, bad_sig=False, bad_version=False,
         reserve_header=0, reserve_folder=0, reserve_data=0, extra=b""):
    content_all = b"".join(c for _, c in files)
    cfdata = b""
    pos = 0
    nblocks = 0
    while pos < len(content_all):
        chunk = content_all[pos:pos + 32768]
        if tcomp == 1:
            co = zlib.compressobj(9, zlib.DEFLATED, -15)
            comp = b"CK" + co.compress(chunk) + co.flush()
        elif tcomp == 0:
            comp = chunk
        else:
            comp = b"XX" + chunk
        cfdata += struct.pack("<IHH", 0, len(comp), len(chunk)) + comp + (b"R" * reserve_data)
        pos += len(chunk)
        nblocks += 1
    c_folders = 1
    c_files = len(files)
    off_folder = 36 + (4 if (flags & 0x0004) else 0) + reserve_header
    off_files = off_folder + 8 + reserve_folder
    files_blob = b""
    uoff = 0
    for name, content in files:
        nameb = name.encode("utf-8") + b"\x00"
        files_blob += struct.pack("<IIHHHH", len(content), uoff, 0, 0, 0, 0) + nameb
        uoff += len(content)
    off_cfdata = off_files + len(files_blob)
    cb_cabinet = off_cfdata + len(cfdata) + len(extra)
    header = bytearray(struct.pack(
        "<4sIII IIBB HHHHH",
        b"BAD!" if bad_sig else b"MSCF", 0, cb_cabinet, 0, off_files, 0,
        9 if bad_version else 3, 9 if bad_version else 1,
        c_folders, c_files, flags, 1234, 0))
    if flags & 0x0004:
        header += struct.pack("<HBB", reserve_header, reserve_folder, reserve_data)
        header += b"H" * reserve_header
    folder = struct.pack("<IHH", off_cfdata, nblocks, tcomp) + (b"F" * reserve_folder)
    return bytes(header) + folder + files_blob + cfdata + extra


def main() -> int:
    files = [("hello.txt", b"Hello CAB!\r\n"), ("sub/dir.bin", bytes(range(256)) * 4)]
    for name, t in (("NONE", 0), ("MSZIP", 1)):
        out = cab.ler_cab(_cab(files, t), limite_bytes=10 * 1024 * 1024)
        checa(sorted(out.keys()) == ["hello.txt", "sub/dir.bin"] and
              out["hello.txt"] == files[0][1] and out["sub/dir.bin"] == files[1][1],
              f"CAB {name}: extrai nomes e bytes")

    # reserve presente
    out = cab.ler_cab(_cab(files, 1, flags=0x0004, reserve_header=8, reserve_folder=2, reserve_data=4),
                      limite_bytes=10 * 1024 * 1024)
    checa(out["hello.txt"] == files[0][1], "CAB MSZIP com reserve (header/folder/data)")

    # erros
    casos = [
        ("assinatura inválida", _cab(files, 0, bad_sig=True), "assinatura"),
        ("versão inválida", _cab(files, 0, bad_version=True), "vers"),
        ("LZX rejeitado", _cab(files, 3), "LZX"),
        ("Quantum rejeitado", _cab(files, 2), "Quantum"),
        ("multi-volume rejeitado", _cab(files, 0, flags=0x0001), "multi-volume"),
        ("truncado", _cab(files, 0)[:40], "cab"),
    ]
    for nome, blob, frag in casos:
        try:
            cab.ler_cab(blob, limite_bytes=10 * 1024 * 1024)
            checa(False, f"rejeita {nome}")
        except Exception as e:  # noqa: BLE001
            checa(frag.lower() in str(e).lower(), f"rejeita {nome} ({e})")

    # limite
    try:
        cab.ler_cab(_cab(files, 1), limite_bytes=10)
        checa(False, "rejeita limite excedido")
    except Exception as e:  # noqa: BLE001
        checa("limite" in str(e).lower(), f"rejeita limite excedido ({e})")

    # ops + CLI
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        cab_path = td / "a.cab"
        cab_path.write_bytes(_cab(files, 1))
        r = ops.op_uncab(cab_path, saida=td / "out", limite_mib=1)
        checa(r["ok"] and r["n_arquivos"] == 2 and (td / "out" / "hello.txt").read_bytes() == files[0][1],
              "ops.op_uncab extrai")
        exe = sys.executable
        cmd = [exe, "-m", "gpurar", "uncab", str(cab_path), "-o", str(td / "out2"), "--json"]
        p = subprocess.run(cmd, cwd=RAIZ, capture_output=True, text=True)
        checa(p.returncode == 0 and '"ok": true' in p.stdout.lower() and (td / "out2" / "sub" / "dir.bin").exists(),
              f"CLI python uncab --json (rc={p.returncode} err={p.stderr.strip()[:120]})")

        # CLI Rust
        native = RAIZ / "native" / ("gpurar-native.exe" if os.name == "nt" else "gpurar-native")
        if native.exists():
            p2 = subprocess.run([str(native), "uncab", str(cab_path), "-o", str(td / "out3"), "--json"],
                                capture_output=True, text=True)
            checa(p2.returncode == 0 and '"ok":true' in p2.stdout.replace(' ', '').lower()
                  and (td / "out3" / "hello.txt").read_bytes() == files[0][1],
                  f"CLI Rust uncab --json (rc={p2.returncode} err={p2.stderr.strip()[:120]})")
            p3 = subprocess.run([str(native), "uncab", str(td / "bad.cab")], capture_output=True, text=True)
            # create bad LZX
            (td / "bad.cab").write_bytes(_cab(files, 3))
            p3 = subprocess.run([str(native), "uncab", str(td / "bad.cab"), "-o", str(td / "badout")],
                                capture_output=True, text=True)
            checa(p3.returncode != 0 and "LZX" in (p3.stdout + p3.stderr),
                  "CLI Rust uncab rejeita LZX")
        else:
            print("  PULADO CLI Rust uncab (binário ausente)")

    # traversal
    bad = _cab([("../evil.txt", b"x")], 0)
    try:
        cab.ler_cab(bad)
        checa(False, "rejeita path traversal")
    except Exception:
        checa(True, "rejeita path traversal")

    return 1 if falhas else 0


if __name__ == "__main__":
    raise SystemExit(main())
