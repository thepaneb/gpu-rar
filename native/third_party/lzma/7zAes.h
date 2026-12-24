/* 7zAes.h -- 7z AES-256 decoder (KDF SHA-256 + AES-CBC)
   Minimal C implementation for gpu-rar (public domain style, based on 7-Zip spec). */
#ifndef ZIP7_INC_7Z_AES_H
#define ZIP7_INC_7Z_AES_H

#include "7zTypes.h"
#include "Aes.h"

EXTERN_C_BEGIN

#define k7zAesKeySize 32
#define k7zAesSaltSizeMax 16
#define k7zAesIvSize 16

typedef struct
{
  unsigned NumCyclesPower;
  unsigned SaltSize;
  Byte Salt[k7zAesSaltSizeMax];
  Byte Iv[k7zAesIvSize];
  /* password as UTF-16LE bytes (as stored in 7z props / provided by caller) */
  Byte *Password;
  size_t PasswordSize;
  /* derived */
  Byte Key[k7zAesKeySize];
  /* must be 16-byte aligned for AES HW; allocate dynamically or use aligned stack */
  UInt32 Aes[AES_NUM_IVMRK_WORDS];
} C7zAes;

void C7zAes_Init(C7zAes *p);
void C7zAes_Free(C7zAes *p, ISzAllocPtr alloc);
SRes C7zAes_SetPassword(C7zAes *p, const Byte *data, size_t size, ISzAllocPtr alloc);
/* props: 7z AES coder properties */
SRes C7zAes_SetProps(C7zAes *p, const Byte *data, size_t size);
void C7zAes_DeriveKey(C7zAes *p);
/* decrypts in place, size must be multiple of 16 */
void C7zAes_Decode(C7zAes *p, Byte *data, size_t size);

EXTERN_C_END
/* global password for 7z decoder (used by 7zDec.c AES support) */
void SzSetPassword(const Byte *pass, size_t size);

#endif
