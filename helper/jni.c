//go:build android || helperjni

#include <jni.h>
#include <stdlib.h>
#include <string.h>
#include "_cgo_export.h"

// Keep UTF-8 bytes intact. Don't pin the game heap during the search.
JNIEXPORT jbyteArray JNICALL
Java_io_github_chorusfruit_majsoulmax_MahjongEngine_analyze(JNIEnv *env, jclass cls, jbyteArray payload) {
    jsize size = (*env)->GetArrayLength(env, payload);
    if (size <= 0 || size > 256 * 1024) return NULL;
    char *request = malloc(size);
    if (!request) return NULL;
    (*env)->GetByteArrayRegion(env, payload, 0, size, (jbyte *)request);
    if ((*env)->ExceptionCheck(env)) {
        free(request);
        return NULL;
    }
    char *advice = MajsoulAnalyze(request, size);
    free(request);
    jsize len = (jsize)strlen(advice);
    jbyteArray result = (*env)->NewByteArray(env, len);
    if (result) (*env)->SetByteArrayRegion(env, result, 0, len, (jbyte *)advice);
    free(advice);
    return result;
}
