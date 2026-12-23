package main

import (
	"cmp"
	_ "embed"
	"encoding/binary"
	"fmt"
	"hash/crc32"
	"math"
	"slices"
)

//go:embed value.bin
var weights []byte

const modelHorizon = 5

// Output-major float32 weights exported by tools/train_neural.py.
type valueNetwork struct {
	Mean, Scale [featureCount]float32
	W1          [32][featureCount]float32
	B1          [32]float32
	W2          [16][32]float32
	B2          [16]float32
	Output      [16]float32
	Bias        float32
}

var network = loadNetwork(weights)

func loadNetwork(b []byte) *valueNetwork {
	var m valueNetwork
	if len(b) != binary.Size(m)+8 || string(b[:4]) != "MSV1" {
		return nil
	}
	body := b[:len(b)-4]
	if crc32.ChecksumIEEE(body) != binary.LittleEndian.Uint32(b[len(body):]) {
		return nil
	}
	if _, err := binary.Decode(body[4:], binary.LittleEndian, &m); err != nil {
		return nil
	}
	for _, v := range m.Scale {
		if !(v > 0) {
			return nil
		}
	}
	return &m
}

func linear(input, weights []float32, bias float32) float32 {
	for i, w := range weights {
		bias += w * input[i]
	}
	return bias
}

func (m *valueNetwork) predict(x [featureCount]float32) float64 {
	for i, v := range x {
		x[i] = (v - m.Mean[i]) * m.Scale[i]
	}
	var hidden [32]float32
	for i, w := range m.W1 {
		hidden[i] = max(0, linear(x[:], w[:], m.B1[i]))
	}
	var next [16]float32
	for i, w := range m.W2 {
		next[i] = max(0, linear(hidden[:], w[:], m.B2[i]))
	}
	return float64(linear(next[:], m.Output[:], m.Bias))
}

// Use the network only to compare legal same-shanten alternatives. Rules
// retain control of yaku, danger, calls, riichi, North and winning actions.
// The resulting ordering also seeds the existing adaptive search.
func (r *round) rankNeural(options []candidate, d danger) {
	best := options[0]
	horizon := min(modelHorizon, r.remainingDraws())
	if network == nil || horizon < 2 || best.shanten < 1 || !best.viable() ||
		r.p.IsRiichi || r.canNorth || d.fold || len(d.seats) > 0 || len(r.calls) > 0 ||
		r.last.name == "meld" || r.me < 0 {
		return
	}
	// Score the same tier only, in the order produced by the rule engine.
	n := 0
	var gain [14]float64
	for i, c := range options {
		if c.shanten != best.shanten || !c.viable() || c.furiten != best.furiten {
			break
		}
		y := network.predict(r.features(c, horizon))
		if math.IsNaN(y) || math.IsInf(y, 0) {
			return
		}
		gain[i] = max(0, min(float64(min(c.shanten, horizon)), y))
		n++
	}
	for i := range n {
		c := &options[i]
		c.predictedGain = gain[i]
		c.predictedDraws = horizon
		// Bound the learned adjustment to 20% of each candidate's score.
		// Keep the two-draw and dora preferences when predictions are close.
		change := (gain[i] - gain[0]) / max(gain[0], 0.1)
		c.score *= 1 + min(0.2, max(-0.2, 0.6*change))
	}
	slices.SortStableFunc(options[:n], func(a, b candidate) int { return cmp.Compare(b.score, a.score) })
}

func neuralStatus(gain float64, draws int) string {
	if network == nil {
		return "模型不可用 · 使用传统算法"
	}
	if draws == 0 {
		return "神经网络模式 · 本巡按规则判断"
	}
	return fmt.Sprintf("神经网络 · %d 摸预计降 %.2f 向听", draws, gain)
}
