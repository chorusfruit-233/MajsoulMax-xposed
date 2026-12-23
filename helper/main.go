// The embedded engine links mahjong-helper's util and model packages only.
// Its CLI, HTTP server, network clients and storage are not part of the APK.
package main

import (
	"encoding/json"
	"slices"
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
	Heading  string       `json:"heading"`
	Metric   string       `json:"metric,omitempty"`
	Decision string       `json:"decision,omitempty"`
	Reason   string       `json:"reason,omitempty"`
	Context  string       `json:"context,omitempty"`
	Counts   string       `json:"counts,omitempty"`
	Waits    string       `json:"waits,omitempty"`
	Other    string       `json:"other,omitempty"`
	Note     string       `json:"note,omitempty"`
	Forecast string       `json:"forecast,omitempty"`
	Neural   string       `json:"neural,omitempty"`
	Mortal   *mortalInput `json:"mortal,omitempty"`
	Defense  string       `json:"defense,omitempty"`
	Idle     bool         `json:"idle,omitempty"`
	Invalid  bool         `json:"invalid,omitempty"`
	Ticket   int64        `json:"ticket,omitempty"`
	Depth    int          `json:"depth,omitempty"`
	Samples  int          `json:"samples,omitempty"`
}

func process(raw []byte) []byte { return consume(raw, false) }

func consume(raw []byte, applyOnly bool) (out []byte) {
	return consumeMode(raw, applyOnly, false)
}

func consumeMode(raw []byte, applyOnly, neural bool) (out []byte) {
	mu.Lock()
	defer mu.Unlock()
	pending.reset()
	var event action
	applied := false
	defer func() {
		if recover() != nil {
			pending.reset()
			if event.Name == "practice" {
				out = marshal(advice{Heading: "手牌格式有误", Invalid: true})
			} else if applied {
				out = marshal(advice{Heading: "本巡分析暂停", Note: "收到下一次牌局动作后继续分析。", Idle: true})
			} else {
				live = round{status: outOfSync}
				out = marshal(outOfSync)
			}
		}
	}()
	if len(raw) > 256*1024 || json.Unmarshal(raw, &event) != nil {
		live = round{status: outOfSync}
		return marshal(outOfSync)
	}
	var a advice
	if event.Name == "practice" {
		a = practiceFor(event.Hand, &pending, neural, event.Players)
	} else {
		deadline := time.Now().Add(8 * time.Millisecond)
		if event.Name != "refresh" {
			live.update(event)
		}
		if applyOnly {
			return nil
		}
		// Start the response clock before processing the event, including restores.
		applied = true
		snapshot := live.analysisCopy()
		snapshot.neural = neural
		snapshot.firstDeadline = deadline
		a = snapshot.current(&pending)
		if neural && snapshot.p != nil && !a.Idle && a.Heading != "和牌形" {
			a.Mortal = snapshot.mortalInput()
		}
	}
	if pending.limit > 0 {
		serial++
		a.Ticket = serial
		pending.ticket = serial
		pending.context = a.Context
	}
	return marshal(a)
}

// Scoring tries candidate draws and discards in place. Even an interrupted
// calculation must leave the input hand intact for the next live update.
func (r round) analysisCopy() round {
	if r.p != nil {
		p := *r.p
		p.HandTiles34 = slices.Clone(p.HandTiles34)
		p.LeftTiles34 = slices.Clone(p.LeftTiles34)
		p.NumRedFives = slices.Clone(p.NumRedFives)
		p.DiscardTiles = slices.Clone(p.DiscardTiles)
		r.p = &p
	}
	return r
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
