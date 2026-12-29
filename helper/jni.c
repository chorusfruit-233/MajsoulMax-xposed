//go:build android || helperjni

#include <jni.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "_cgo_export.h"

static jbyteArray response(JNIEnv *env, char *advice) {
    if (!advice) return NULL;
    jsize len = (jsize)strlen(advice);
    jbyteArray result = (*env)->NewByteArray(env, len);
    if (result && len) (*env)->SetByteArrayRegion(env, result, 0, len, (jbyte *)advice);
    free(advice);
    return result;
}

// Keep UTF-8 bytes intact. Don't pin the game heap during the search.
JNIEXPORT jbyteArray JNICALL
Java_io_github_chorusfruit_majsoulmax_MahjongEngine_analyze(JNIEnv *env, jclass cls, jbyteArray payload, jboolean applyOnly, jboolean neural) {
    jsize size = (*env)->GetArrayLength(env, payload);
    if (size <= 0 || size > 256 * 1024) return NULL;
    char *request = malloc(size);
    if (!request) return NULL;
    (*env)->GetByteArrayRegion(env, payload, 0, size, (jbyte *)request);
    if ((*env)->ExceptionCheck(env)) {
        free(request);
        return NULL;
    }
    char *advice = MajsoulAnalyze(request, size, applyOnly, neural);
    free(request);
    return response(env, advice);
}

JNIEXPORT jbyteArray JNICALL
Java_io_github_chorusfruit_majsoulmax_MahjongEngine_step(JNIEnv *env, jclass cls, jlong ticket, jint micros) {
    return response(env, MajsoulStep(ticket, micros));
}

// A Go c-shared runtime owns process-lifetime threads and cannot be dlclosed.
// Export only its two stateless JNI entry addresses, never a JNIEnv or class.
JNIEXPORT jlong JNICALL
Java_io_github_chorusfruit_majsoulmax_MahjongEngine_bindings(JNIEnv *env, jclass cls) {
    static const JNINativeMethod methods[] = {
        {"analyze", "([BZZ)[B", (void *)Java_io_github_chorusfruit_majsoulmax_MahjongEngine_analyze},
        {"step", "(JI)[B", (void *)Java_io_github_chorusfruit_majsoulmax_MahjongEngine_step}
    };
    return (jlong)(intptr_t)methods;
}
