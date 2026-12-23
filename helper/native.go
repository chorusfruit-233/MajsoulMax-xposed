//go:build android || helperjni

package main

/*
#include <stdlib.h>
*/
import "C"
import (
	"time"
	"unsafe"
)

// All input is copied and the caller owns the returned C string.
//
//export MajsoulAnalyze
func MajsoulAnalyze(payload *C.char, size C.int, applyOnly, neural C.int) *C.char {
	return C.CString(string(consumeMode(C.GoBytes(unsafe.Pointer(payload), size), applyOnly != 0, neural != 0)))
}

//export MajsoulStep
func MajsoulStep(ticket C.longlong, micros C.int) *C.char {
	data := resume(int64(ticket), time.Duration(micros)*time.Microsecond)
	if data == nil {
		return nil
	}
	return C.CString(string(data))
}
