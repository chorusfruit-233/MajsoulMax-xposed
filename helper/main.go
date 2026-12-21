// The embedded engine links mahjong-helper's util and model packages only.
// Its CLI, HTTP server, network clients and storage are not part of the APK.
package main

import (
	"encoding/json"
	"sync"
	"time"

	"github.com/EndlessCheng/mahjong-helper/util"
)

func main() {}

// A process owns one live table. Offline hands are always evaluated separately.
var mu sync.Mutex
var live round
var pending search
var serial int64

type advice struct {
	Heading  string `json:"heading"`
	Metric   string `json:"metric,omitempty"`
	Decision string `json:"decision,omitempty"`
	Reason   string `json:"reason,omitempty"`
	Context  string `json:"context,omitempty"`
	Counts   string `json:"counts,omitempty"`
	Waits    string `json:"waits,omitempty"`
	Other    string `json:"other,omitempty"`
	Note     string `json:"note,omitempty"`
	Forecast string `json:"forecast,omitempty"`
	Defense  string `json:"defense,omitempty"`
	Idle     bool   `json:"idle,omitempty"`
	Invalid  bool   `json:"invalid,omitempty"`
	Ticket   int64  `json:"ticket,omitempty"`
	Depth    int    `json:"depth,omitempty"`
	Samples  int    `json:"samples,omitempty"`
}

func process(raw []byte) []byte { return consume(raw, false) }

func consume(raw []byte, applyOnly bool) (out []byte) {
	mu.Lock()
	defer mu.Unlock()
	pending.reset()
	var event action
	defer func() {
		if recover() != nil {
			pending.reset()
			if event.Name == "practice" {
				out = marshal(advice{Heading: "手牌格式有误", Invalid: true})
			} else {
				live = round{}
				out = marshal(outOfSync)
			}
		}
	}()
	if len(raw) > 256*1024 || json.Unmarshal(raw, &event) != nil {
		live = round{}
		return marshal(outOfSync)
	}
	var a advice
	if event.Name == "practice" {
		a = practiceWith(event.Hand, &pending)
	} else {
		deadline := time.Now().Add(8 * time.Millisecond)
		live.update(event)
		if applyOnly {
			return nil
		}
		// Start the response clock before processing the event, including restores.
		snapshot := live
		snapshot.firstDeadline = deadline
		a = snapshot.current(&pending)
	}
	if pending.limit > 0 {
		serial++
		a.Ticket = serial
		pending.ticket = serial
		pending.context = a.Context
	}
	return marshal(a)
}

func marshal(a advice) []byte {
	b, _ := json.Marshal(a)
	return b
}

func tile(s string) (int, bool) {
	if len(s) != 2 || s[0] < '0' || s[0] > '9' {
		return -1, false
	}
	t, red, err := util.StrToTile34(s)
	if err != nil {
		return -1, false
	}
	return t, red
}
