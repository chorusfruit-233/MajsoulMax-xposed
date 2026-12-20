//go:build android || helperjni

package main

/*
#include <stdlib.h>
*/
import "C"
import "unsafe"

// All input is copied and the caller owns the returned C string.
//
//export MajsoulAnalyze
func MajsoulAnalyze(payload *C.char, size C.int) *C.char {
	return C.CString(string(process(C.GoBytes(unsafe.Pointer(payload), size))))
}
