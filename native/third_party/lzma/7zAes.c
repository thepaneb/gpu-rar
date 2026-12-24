/* 7zAes.c -- 7z AES-256 decoder (KDF SHA-256 + AES-CBC)
   Minimal C implementation for gpu-rar.
   KDF matches 7-Zip: SHA-256 over (salt||password_utf16le||counter_le64) repeated 2^NumCyclesPower. */

#include "Precomp.h"
#include "7zAes.h"
#include "Aes.h"
#include "Sha256.h"
#include <string.h>

static void *SzAlloc(ISzAllocPtr alloc, size_t size) { return ISzAlloc_Alloc(alloc, size); }
static void SzFree(ISzAllocPtr alloc, void *p) { ISzAlloc_Free(alloc, p); }

void C7zAes_Init(C7zAes *p)
{
  p->NumCyclesPower = 0;
  p->SaltSize = 0;
  p->Password = NULL;
  p->PasswordSize = 0;
  memset(p->Salt, 0, sizeof(p->Salt));
  memset(p->Iv, 0, sizeof(p->Iv));
  memset(p->Key, 0, sizeof(p->Key));
}

void C7zAes_Free(C7zAes *p, ISzAllocPtr alloc)
{
  if (p->Password) { SzFree(alloc, p->Password); p->Password = NULL; }
  p->PasswordSize = 0;
}

SRes C7zAes_SetPassword(C7zAes *p, const Byte *data, size_t size, ISzAllocPtr alloc)
{
  if (p->Password) { SzFree(alloc, p->Password); p->Password = NULL; p->PasswordSize = 0; }
  if (size == 0) return SZ_OK;
  p->Password = (Byte *)SzAlloc(alloc, size);
  if (!p->Password) return SZ_ERROR_MEM;
  memcpy(p->Password, data, size);
  p->PasswordSize = size;
  return SZ_OK;
}

SRes C7zAes_SetProps(C7zAes *p, const Byte *data, size_t size)
{
  UInt32 i;
  UInt32 saltSize, ivSize;
  const Byte *d;
  Byte b0, b1;
  p->NumCyclesPower = 0;
  p->SaltSize = 0;
  memset(p->Salt, 0, sizeof(p->Salt));
  memset(p->Iv, 0, sizeof(p->Iv));
  if (size == 0) return SZ_OK;
  d = data;
  b0 = d[0];
  p->NumCyclesPower = b0 & 0x3F;
  if ((b0 & 0xC0) == 0)
    return (size == 1) ? SZ_OK : SZ_ERROR_UNSUPPORTED;
  saltSize = (b0 >> 7) & 1;
  ivSize = (b0 >> 6) & 1;
  if (size < 2) return SZ_ERROR_DATA;
  b1 = d[1];
  saltSize += (b1 >> 4);
  ivSize += (b1 & 0x0F);
  if (2 + saltSize + ivSize > size) return SZ_ERROR_DATA;
  if (saltSize > k7zAesSaltSizeMax || ivSize > k7zAesIvSize) return SZ_ERROR_UNSUPPORTED;
  p->SaltSize = saltSize;
  d += 2;
  for (i = 0; i < saltSize; i++) p->Salt[i] = d[i];
  d += saltSize;
  for (i = 0; i < ivSize; i++) p->Iv[i] = d[i];
  return SZ_OK;
}

void C7zAes_DeriveKey(C7zAes *p)
{
  if (p->NumCyclesPower == 0x3F)
  {
    size_t pos = 0;
    size_t i;
    for (i = 0; i < p->SaltSize && pos < k7zAesKeySize; i++) p->Key[pos++] = p->Salt[i];
    for (i = 0; i < p->PasswordSize && pos < k7zAesKeySize; i++) p->Key[pos++] = p->Password[i];
    for (; pos < k7zAesKeySize; pos++) p->Key[pos] = 0;
  }
  else
  {
    CSha256 sha;
    UInt64 round;
    UInt64 numRounds = ((UInt64)1) << p->NumCyclesPower;
    Byte ctr[8];
    unsigned k;
    memset(ctr, 0, sizeof(ctr));
    Sha256_Init(&sha);
    for (round = 0; round < numRounds; round++)
    {
      Sha256_Update(&sha, p->Salt, p->SaltSize);
      Sha256_Update(&sha, p->Password, p->PasswordSize);
      Sha256_Update(&sha, ctr, 8);
      for (k = 0; k < 8; k++)
        if (++ctr[k] != 0) break;
    }
    Sha256_Final(&sha, p->Key);
  }
}

void C7zAes_Decode(C7zAes *p, Byte *data, size_t size)
{
  size_t numBlocks = size / AES_BLOCK_SIZE;
#if defined(_MSC_VER)
  __declspec(align(16)) UInt32 aes[AES_NUM_IVMRK_WORDS];
#else
  __attribute__((aligned(16))) UInt32 aes[AES_NUM_IVMRK_WORDS];
#endif
  if (numBlocks == 0) return;
  AesGenTables();
  Aes_SetKey_Dec(aes + 4, p->Key, k7zAesKeySize);
  AesCbc_Init(aes, p->Iv);
  g_AesCbc_Decode(aes, data, numBlocks);
}
