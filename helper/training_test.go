//go:build train

package main

import (
	"bufio"
	"encoding/binary"
	"math/rand/v2"
	"os"
	"slices"
	"strconv"
	"testing"

	"github.com/EndlessCheng/mahjong-helper/util/model"
)

// Synthetic positions only. This generator is compiled into a test executable,
// never into the app. Use separate processes for the single-threaded suit cache.
func trainingTable(rng *rand.Rand) round {
	var r round
	players := 3 + rng.IntN(2)
	r.initTable(action{Players: players, Self: new(0), Dealer: rng.IntN(players), Wind: rng.IntN(2)})
	p := r.p
	melds := max(0, rng.IntN(8)-4)
	for len(p.Melds) < melds {
		t := rng.IntN(34)
		if p.LeftTiles34[t] < 3 {
			continue
		}
		m := model.Meld{MeldType: model.MeldTypePon, Tiles: []int{t, t, t}, CalledTile: t}
		if players == 4 && t < 27 && t%9 < 7 && rng.IntN(2) == 0 && p.LeftTiles34[t+1] > 0 && p.LeftTiles34[t+2] > 0 {
			m.MeldType = model.MeldTypeChi
			m.Tiles = []int{t, t + 1, t + 2}
		}
		for _, k := range m.Tiles {
			r.expose(k)
		}
		p.Melds = append(p.Melds, m)
	}
	var deck []int
	for t, n := range p.LeftTiles34 {
		for range n {
			deck = append(deck, t)
		}
	}
	rng.Shuffle(len(deck), func(i, j int) { deck[i], deck[j] = deck[j], deck[i] })
	var pos position
	for _, t := range deck[:13-3*melds] {
		pos.tiles[t]++
		r.expose(t)
	}
	deck = deck[13-3*melds:]
	// Vary the visible pool and improve some hands before the training decision.
	turns := rng.IntN(13)
	s := search{table: &r, open: p.IsNaki(), limit: 18}
	for i := 0; i < turns; i++ {
		for _, t := range deck[:players] {
			r.expose(t)
		}
		var left [34]uint8
		for t, n := range p.LeftTiles34 {
			left[t] = uint8(n)
		}
		pos.play(&s, deck[0], &left, i+1)
		deck = deck[players:]
		if pos.shanten == 0 {
			break
		}
	}
	for t, n := range pos.tiles {
		p.HandTiles34[t] = int(n)
		if pos.river>>t&1 != 0 {
			p.DiscardTiles = append(p.DiscardTiles, t)
		}
	}
	t := deck[0]
	p.HandTiles34[t]++
	r.expose(t)
	return r
}

func TestGenerateTraining(t *testing.T) {
	get := func(key string) int {
		v, err := strconv.Atoi(os.Getenv(key))
		if err != nil {
			t.Fatal(err)
		}
		return v
	}
	seed, count, paths := get("SEED"), get("ROWS"), get("PATHS")
	rng := rand.New(rand.NewPCG(uint64(seed), 0x6155))
	f, err := os.Create(os.Getenv("DATA"))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	w := bufio.NewWriter(f)
	for i := 0; i < count; {
		r := trainingTable(rng)
		h := newHand(r.p.HandTiles34, len(r.p.Melds))
		var options []candidate
		minimum := 99
		for t, n := range r.p.HandTiles34 {
			if n == 0 {
				continue
			}
			path := h.remove(t, n).solve()
			dist := path.shanten()
			if dist < minimum {
				minimum = dist
				options = nil
			}
			if dist != minimum || dist < 1 {
				continue
			}
			c := candidate{discard: t, shanten: dist, mask: path.mask()}
			c.count = copies(c.mask, r.p.LeftTiles34)
			if c.count > 0 {
				options = append(options, c)
			}
		}
		if len(options) == 0 {
			continue
		}
		rng.Shuffle(len(options), func(i, j int) { options[i], options[j] = options[j], options[i] })
		slices.SortStableFunc(options, func(a, b candidate) int { return b.count - a.count })
		if len(options) > 2 {
			options[1] = options[1+rng.IntN(len(options)-1)]
			options = options[:2]
		}
		horizon := min(5, 2+rng.IntN(7))
		var s search
		s.prepare(&r, danger{}, options)
		if s.n == 0 {
			continue
		}
		// The horizon is a model window, not an exhaustive draw: an open
		// yaku-less wait must not earn credit on its final simulated turn.
		s.limit = horizon + 1
		var gains [maxChoices]int
		for range paths {
			tr := trajectory{hands: s.initial, left: s.unseen, order: s.deck}
			for j := range horizon {
				k := j + rng.IntN(s.total-j)
				tr.order[j], tr.order[k] = tr.order[k], tr.order[j]
				s.advancePath(&tr)
			}
			for k := range s.n {
				gains[k] += minimum - tr.hands[k].shanten
			}
		}
		for k := 0; k < s.n && i < count; k++ {
			x := r.features(s.choices[k], horizon)
			if err := binary.Write(w, binary.LittleEndian, x); err != nil {
				t.Fatal(err)
			}
			if err := binary.Write(w, binary.LittleEndian, float32(gains[k])/float32(paths)); err != nil {
				t.Fatal(err)
			}
			i++
		}
	}
	if err := w.Flush(); err != nil {
		t.Fatal(err)
	}
}
