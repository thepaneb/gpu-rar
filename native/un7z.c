/* un7z.c - leitor/extrator 7z faseado (LZMA SDK, domínio público).
 * Fase 1: listagem e extração segura (Copy/LZMA/LZMA2/BCJ/Delta/PPMd7).
 * Rejeita caminhos inseguros; aplica limite de extração.
 *
 * Build (MSVC, a partir de native/):
 *   cl /O2 /DNDEBUG /I third_party/lzma un7z.c ^
 *      third_party/lzma/7zAlloc.c third_party/lzma/7zArcIn.c third_party/lzma/7zBuf.c ^
 *      third_party/lzma/7zBuf2.c third_party/lzma/7zCrc.c third_party/lzma/7zCrcOpt.c ^
 *      third_party/lzma/7zDec.c third_party/lzma/7zStream.c third_party/lzma/7zFile.c ^
 *      third_party/lzma/Bcj2.c third_party/lzma/Bra.c third_party/lzma/Bra86.c ^
 *      third_party/lzma/CpuArch.c third_party/lzma/Delta.c third_party/lzma/LzmaDec.c ^
 *      third_party/lzma/Lzma2Dec.c third_party/lzma/Ppmd7.c third_party/lzma/Ppmd7Dec.c ^
 *      /Fe:un7z.exe
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <sys/stat.h>
#ifdef _WIN32
#include <direct.h>
#include <io.h>
#define MKDIR(p) _mkdir(p)
#define PATH_SEP '\\'
#else
#include <unistd.h>
#define MKDIR(p) mkdir(p, 0755)
#define PATH_SEP '/'
#endif

#include "7z.h"
#include "7zAlloc.h"
#include "7zCrc.h"
#include "7zFile.h"
#include "7zAes.h"

static void *SzAlloc_Impl(ISzAllocPtr p, size_t size) { (void)p; return malloc(size); }
static void SzFree_Impl(ISzAllocPtr p, void *address) { (void)p; free(address); }
static const ISzAlloc g_Alloc = { SzAlloc_Impl, SzFree_Impl };

static void die(const char *msg) { fprintf(stderr, "erro: %s\n", msg); exit(2); }

static int is_sep(char c) { return c == '/' || c == '\\'; }

static int path_is_unsafe(const char *p) {
    size_t i;
    if (!p || !p[0]) return 1;
    /* absoluto (unix ou windows) ou drive */
    if (is_sep(p[0])) return 1;
    if (p[0] && p[1] == ':') return 1;
    /* componente ".." ou "." vazio perigoso, e barras invertidas normalizadas */
    for (i = 0; p[i]; i++) {
        unsigned char c = (unsigned char)p[i];
        if (c < 0x20) return 1; /* controle */
        if (c == ':') return 1;
    }
    /* checa componentes */
    {
        const char *s = p;
        while (*s) {
            const char *e = s;
            size_t n;
            while (*e && !is_sep(*e)) e++;
            n = (size_t)(e - s);
            if (n == 0) return 1; /* vazio (// ou fim com /) */
            if (n == 1 && s[0] == '.') return 1;
            if (n == 2 && s[0] == '.' && s[1] == '.') return 1;
            /* espaço/ponto finais (problema no Windows) */
            if (s[n-1] == ' ' || s[n-1] == '.') return 1;
            if (!*e) break;
            s = e + 1;
            if (!*s) return 1; /* termina com separador */
        }
    }
    return 0;
}

static void norm_seps(char *p) {
    for (; *p; p++) if (*p == '\\') *p = '/';
}

static int mk_parent_dirs(const char *path) {
    char tmp[1024];
    size_t n = strlen(path);
    size_t i;
    if (n == 0 || n >= sizeof(tmp)) return -1;
    memcpy(tmp, path, n + 1);
    for (i = 0; i < n; i++) {
        if (tmp[i] == '/') {
            char saved = tmp[i];
            tmp[i] = 0;
            if (tmp[0]) {
#ifdef _WIN32
                _mkdir(tmp);
#else
                mkdir(tmp, 0755);
#endif
            }
            tmp[i] = saved;
        }
    }
    return 0;
}

static char *utf16_to_utf8(const UInt16 *s, size_t len) {
    /* conversão simples BMP->UTF-8 suficiente para nomes de arquivo */
    size_t i;
    size_t cap = len * 3 + 1;
    char *out = (char *)malloc(cap);
    size_t o = 0;
    if (!out) return NULL;
    for (i = 0; i < len; i++) {
        unsigned int c = s[i];
        if (c >= 0xD800 && c <= 0xDBFF && i + 1 < len) {
            unsigned int c2 = s[i + 1];
            if (c2 >= 0xDC00 && c2 <= 0xDFFF) { c = 0x10000 + (((c - 0xD800) << 10) | (c2 - 0xDC00)); i++; }
        }
        if (c < 0x80) { out[o++] = (char)c; }
        else if (c < 0x800) { out[o++] = (char)(0xC0 | (c >> 6)); out[o++] = (char)(0x80 | (c & 0x3F)); }
        else if (c < 0x10000) { out[o++] = (char)(0xE0 | (c >> 12)); out[o++] = (char)(0x80 | ((c >> 6) & 0x3F)); out[o++] = (char)(0x80 | (c & 0x3F)); }
        else { out[o++] = (char)(0xF0 | (c >> 18)); out[o++] = (char)(0x80 | ((c >> 12) & 0x3F)); out[o++] = (char)(0x80 | ((c >> 6) & 0x3F)); out[o++] = (char)(0x80 | (c & 0x3F)); }
    }
    out[o] = 0;
    return out;
}

static char *get_name_utf8(const CSzArEx *db, UInt32 i) {
    size_t len = SzArEx_GetFileNameUtf16(db, i, NULL);
    UInt16 *tmp;
    char *out;
    if (len == 0) return NULL;
    tmp = (UInt16 *)malloc(len * sizeof(UInt16));
    if (!tmp) return NULL;
    SzArEx_GetFileNameUtf16(db, i, tmp);
    /* len inclui terminador */
    out = utf16_to_utf8(tmp, len - 1);
    free(tmp);
    return out;
}

static int do_list(const char *arq) {
    CFileInStream archiveStream;
    CLookToRead2 lookStream;
    CSzArEx db;
    SRes res;
    UInt32 i;
    ISzAllocPtr alloc = &g_Alloc;
    UInt16 *nameBuf = NULL;

    if (InFile_Open(&archiveStream.file, arq)) { fprintf(stderr, "erro: não abriu arquivo: %s\n", arq); return 2; }
    FileInStream_CreateVTable(&archiveStream);
    LookToRead2_CreateVTable(&lookStream, False);
    lookStream.buf = (Byte *)ISzAlloc_Alloc(alloc, (1 << 18));
    if (!lookStream.buf) { File_Close(&archiveStream.file); die("OOM"); }
    lookStream.bufSize = (1 << 18);
    lookStream.realStream = &archiveStream.vt;
    LookToRead2_INIT(&lookStream);

    CrcGenerateTable();
    SzArEx_Init(&db);
    res = SzArEx_Open(&db, &lookStream.vt, alloc, alloc);
    if (res != SZ_OK) {
        fprintf(stderr, "erro: não abriu 7z (res=%d). Arquivo inválido, criptografado ou não suportado.\n", (int)res);
        SzArEx_Free(&db, alloc);
        ISzAlloc_Free(alloc, lookStream.buf);
        File_Close(&archiveStream.file);
        return 3;
    }

    for (i = 0; i < db.NumFiles; i++) {
        char *name = get_name_utf8(&db, i);
        UInt64 size = SzArEx_GetFileSize(&db, i);
        int isDir = SzArEx_IsDir(&db, i);
        if (!name) name = _strdup("(sem-nome)");
        printf("%c\t%llu\t%s\n", isDir ? 'D' : 'F', (unsigned long long)size, name);
        free(name);
    }

    SzArEx_Free(&db, alloc);
    ISzAlloc_Free(alloc, lookStream.buf);
    File_Close(&archiveStream.file);
    return 0;
}

static int do_extract(const char *arq, const char *outdir, unsigned long long limite_mib) {
    CFileInStream archiveStream;
    CLookToRead2 lookStream;
    CSzArEx db;
    SRes res;
    UInt32 i;
    UInt32 blockIndex = 0xFFFFFFFF;
    Byte *outBuffer = NULL;
    size_t outBufferSize = 0;
    size_t offset = 0;
    size_t outSizeProcessed = 0;
    unsigned long long total = 0;
    unsigned long long limite = limite_mib * 1024ULL * 1024ULL;
    ISzAllocPtr alloc = &g_Alloc;
    char outbase[1024];

    if (!outdir || !outdir[0]) outdir = ".";
    strncpy(outbase, outdir, sizeof(outbase)-1);
    outbase[sizeof(outbase)-1] = 0;
    /* normaliza separador final */
    { size_t n = strlen(outbase); while (n > 0 && (outbase[n-1]=='/' || outbase[n-1]=='\\')) { outbase[n-1]=0; n--; } }

    if (InFile_Open(&archiveStream.file, arq)) { fprintf(stderr, "erro: não abriu arquivo: %s\n", arq); return 2; }
    FileInStream_CreateVTable(&archiveStream);
    LookToRead2_CreateVTable(&lookStream, False);
    lookStream.buf = (Byte *)ISzAlloc_Alloc(alloc, (1 << 18));
    if (!lookStream.buf) { File_Close(&archiveStream.file); die("OOM"); }
    lookStream.bufSize = (1 << 18);
    lookStream.realStream = &archiveStream.vt;
    LookToRead2_INIT(&lookStream);

    CrcGenerateTable();
    SzArEx_Init(&db);
    res = SzArEx_Open(&db, &lookStream.vt, alloc, alloc);
    if (res != SZ_OK) {
        fprintf(stderr, "erro: não abriu 7z (res=%d). Arquivo inválido, criptografado ou não suportado.\n", (int)res);
        SzArEx_Free(&db, alloc);
        ISzAlloc_Free(alloc, lookStream.buf);
        File_Close(&archiveStream.file);
        return 3;
    }

    for (i = 0; i < db.NumFiles; i++) {
        char *name = get_name_utf8(&db, i);
        int isDir = SzArEx_IsDir(&db, i);
        UInt64 fsize = SzArEx_GetFileSize(&db, i);
        char full[1200];
        FILE *f;
        if (!name) { fprintf(stderr, "erro: nome inválido na entrada %u\n", (unsigned)i); goto fail; }
        norm_seps(name);
        if (path_is_unsafe(name)) { fprintf(stderr, "erro: caminho inseguro no 7z: %s\n", name); free(name); goto fail; }
        if (limite > 0 && (total + fsize) > limite) { fprintf(stderr, "erro: limite de extração excedido\n"); free(name); goto fail; }
        snprintf(full, sizeof(full), "%s/%s", outbase, name);
        if (isDir) {
            mk_parent_dirs(full);
            MKDIR(full);
            free(name);
            continue;
        }
        mk_parent_dirs(full);
        res = SzArEx_Extract(&db, &lookStream.vt, i, &blockIndex, &outBuffer, &outBufferSize,
                             &offset, &outSizeProcessed, alloc, alloc);
        if (res != SZ_OK) {
            fprintf(stderr, "erro: falha ao extrair '%s' (res=%d). Possível codec não suportado/criptografia.\n", name, (int)res);
            free(name);
            goto fail;
        }
        f = fopen(full, "wb");
        if (!f) { fprintf(stderr, "erro: não criou arquivo: %s\n", full); free(name); goto fail; }
        if (outSizeProcessed > 0) {
            if (fwrite(outBuffer + offset, 1, outSizeProcessed, f) != outSizeProcessed) {
                fclose(f); fprintf(stderr, "erro: falha ao escrever: %s\n", full); free(name); goto fail;
            }
        }
        fclose(f);
        total += (unsigned long long)outSizeProcessed;
        printf("OK\t%s\t%llu\n", name, (unsigned long long)outSizeProcessed);
        free(name);
    }

    ISzAlloc_Free(alloc, outBuffer);
    SzArEx_Free(&db, alloc);
    ISzAlloc_Free(alloc, lookStream.buf);
    File_Close(&archiveStream.file);
    return 0;
fail:
    ISzAlloc_Free(alloc, outBuffer);
    SzArEx_Free(&db, alloc);
    ISzAlloc_Free(alloc, lookStream.buf);
    File_Close(&archiveStream.file);
    return 4;
}

static void usage(void) {
    fprintf(stderr,
        "uso:\n"
        "  un7z list <arquivo.7z> [--senha SENHA]\n"
        "  un7z extract <arquivo.7z> <saida_dir> [--limite-mib N] [--senha SENHA]\n");
}

static Byte *utf8_to_utf16le(const char *s, size_t *outBytes) {
    /* minimal UTF-8 -> UTF-16LE (BMP + surrogate pairs not expected for passwords, but handle basic) */
    size_t cap = (strlen(s) + 1) * 4;
    Byte *buf = (Byte *)malloc(cap);
    size_t n = 0;
    const unsigned char *p = (const unsigned char *)s;
    if (!buf) return NULL;
    while (*p) {
        unsigned int cp = 0;
        if (*p < 0x80) { cp = *p++; }
        else if ((*p & 0xE0) == 0xC0) { cp = (*p & 0x1F) << 6; p++; if ((*p & 0xC0) == 0x80) { cp |= (*p & 0x3F); p++; } }
        else if ((*p & 0xF0) == 0xE0) { cp = (*p & 0x0F) << 12; p++; if ((*p & 0xC0) == 0x80) { cp |= (*p & 0x3F) << 6; p++; } if ((*p & 0xC0) == 0x80) { cp |= (*p & 0x3F); p++; } }
        else if ((*p & 0xF8) == 0xF0) { cp = (*p & 0x07) << 18; p++; if ((*p & 0xC0) == 0x80) { cp |= (*p & 0x3F) << 12; p++; } if ((*p & 0xC0) == 0x80) { cp |= (*p & 0x3F) << 6; p++; } if ((*p & 0xC0) == 0x80) { cp |= (*p & 0x3F); p++; } }
        else { cp = 0xFFFD; p++; }
        if (cp <= 0xFFFF) {
            buf[n++] = (Byte)(cp & 0xFF);
            buf[n++] = (Byte)((cp >> 8) & 0xFF);
        } else {
            unsigned int v = cp - 0x10000;
            unsigned int hi = 0xD800 + ((v >> 10) & 0x3FF);
            unsigned int lo = 0xDC00 + (v & 0x3FF);
            buf[n++] = (Byte)(hi & 0xFF); buf[n++] = (Byte)((hi >> 8) & 0xFF);
            buf[n++] = (Byte)(lo & 0xFF); buf[n++] = (Byte)((lo >> 8) & 0xFF);
        }
    }
    *outBytes = n;
    return buf;
}

static void set_password_utf8(const char *senha) {
    size_t n = 0;
    Byte *b = utf8_to_utf16le(senha, &n);
    if (b) { SzSetPassword(b, n); free(b); }
}

int main(int argc, char **argv) {
    const char *cmd;
    if (argc < 3) { usage(); return 1; }
    cmd = argv[1];
    if (strcmp(cmd, "list") == 0) {
        const char *arq; int i;
        if (argc < 3) { usage(); return 1; }
        arq = argv[2];
        for (i = 3; i < argc; i++) {
            if (strcmp(argv[i], "--senha") == 0 && i + 1 < argc) { set_password_utf8(argv[++i]); }
            else if (strncmp(argv[i], "-p", 2) == 0 && argv[i][2]) { set_password_utf8(argv[i] + 2); }
            else { fprintf(stderr, "erro: argumento desconhecido: %s\n", argv[i]); return 1; }
        }
        return do_list(arq);
    } else if (strcmp(cmd, "extract") == 0) {
        const char *arq; const char *outdir; unsigned long long lim = 2048ULL;
        int i;
        if (argc < 4) { usage(); return 1; }
        arq = argv[2]; outdir = argv[3];
        for (i = 4; i < argc; i++) {
            if (strcmp(argv[i], "--limite-mib") == 0 && i + 1 < argc) { lim = strtoull(argv[++i], NULL, 10); }
            else if (strcmp(argv[i], "--senha") == 0 && i + 1 < argc) { set_password_utf8(argv[++i]); }
            else if (strncmp(argv[i], "-p", 2) == 0 && argv[i][2]) { set_password_utf8(argv[i] + 2); }
            else { fprintf(stderr, "erro: argumento desconhecido: %s\n", argv[i]); return 1; }
        }
        return do_extract(arq, outdir, lim);
    } else {
        usage();
        return 1;
    }
}
