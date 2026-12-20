// The embedded engine links mahjong-helper's util and model packages only.
// Its CLI, HTTP server, network clients and storage are not part of the APK.
package main

import (
	"encoding/json"
	"sync"

	"github.com/EndlessCheng/mahjong-helper/util"
)

func main() {}

// A process owns one live table. Offline hands are always evaluated separately.
var mu sync.Mutex
var live round

type advice struct {
	Heading string `json:"heading"`
	Metric  string `json:"metric,omitempty"`
	Context string `json:"context,omitempty"`
	Counts  string `json:"counts,omitempty"`
	Waits   string `json:"waits,omitempty"`
	Other   string `json:"other,omitempty"`
	Note    string `json:"note,omitempty"`
	Defense string `json:"defense,omitempty"`
	Idle    bool   `json:"idle,omitempty"`
	Invalid bool   `json:"invalid,omitempty"`
}

func process(raw []byte) (out []byte) {
	mu.Lock()
	defer mu.Unlock()
	var event action
	defer func() {
		if recover() != nil {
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
	if event.Name == "practice" {
		return marshal(practice(event.Hand))
	}
	return marshal(live.receive(event))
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
