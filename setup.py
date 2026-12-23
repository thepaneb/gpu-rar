"""Build customizado: copia as bibliotecas nativas de ``native/`` para dentro
de ``gpurar/native/`` no pacote construído (wheel/sdist), para que o wheel
seja autossuficiente nas DLLs/so/dylib já compiladas.

As fontes e as libs nativas são opcionais no build: se ``native/`` não tiver
arquivos compilados, o wheel é gerado só com o pacote Python (mesmo
comportamento anterior).
"""

from __future__ import annotations

import sysconfig
from pathlib import Path

from setuptools import setup
from setuptools.command.bdist_wheel import bdist_wheel as _bdist_wheel
from setuptools.command.build_py import build_py as _build_py


class bdist_wheel(_bdist_wheel):
    """Marca o wheel como específico da plataforma (contém DLLs/so/dylib),
    mantendo o pacote Python na raiz do wheel (instalável por extração direta)."""

    def get_tag(self):
        plat = sysconfig.get_platform().replace("-", "_").replace(".", "_")
        return "py3", "none", plat


class build_py(_build_py):
    def run(self) -> None:
        super().run()
        raiz = Path(__file__).resolve().parent
        origem = raiz / "native"
        if not origem.is_dir():
            return
        destino = Path(self.build_lib) / "gpurar" / "native"
        destino.mkdir(parents=True, exist_ok=True)
        # bibliotecas nativas (core C++, CUDA alg2, Deflate/LZ77 etc.) + CLI Rust
        # + ferramentas opcionais (neural C, extrator 7z)
        for padrao in ("*.dll", "*.so", "*.dylib", "gpurar-native", "gpurar-native.exe",
                       "neural1c", "neural1c.exe", "un7z", "un7z.exe"):
            for arq in sorted(origem.glob(padrao)):
                if arq.is_file():
                    self.copy_file(str(arq), str(destino / arq.name))


setup(cmdclass={"build_py": build_py, "bdist_wheel": bdist_wheel})
