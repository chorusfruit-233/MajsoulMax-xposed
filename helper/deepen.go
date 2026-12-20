package main

import (
	"fmt"
	"math"
	"time"
)

const (
	maxDepth   = 10
	maxChoices = 4
	maxSlice   = 2 * time.Millisecond
)

// More distant horizons get more samples. Preserve the prefix already
// played at the previous depth and extend only the missing turns.
var widths = [maxDepth + 1]int{3: 32, 4: 48, 5: 80, 6: 128, 7: 192, 8: 256, 9: 384, 10: 512}

type search struct {
	ticket          int64
	context         string
	table           *round
	risk            danger
	choices         [maxChoices]candidate
	initial         [maxChoices]position
	unseen          [34]uint8
	deck            [136]uint8
	dora            [34]int
	open            bool
	n, total, limit int
	depth, cursor   int
	paths           []trajectory
}

func (s *search) reset() {
	// Release the table and all simulated hands. Reuse bounded storage.
	paths := s.paths
	clear(paths)
	*s = search{paths: paths[:0]}
}

func (s *search) prepare(r *round, d danger, options []candidate) {
	best := options[0]
	if best.shanten <= 0 || r.p.IsRiichi || d.fold || len(r.calls) > 0 || !best.viable() {
		return
	}
	limit := maxDepth
	if r.wallKnown {
		limit = min(limit, r.p.LeftDrawTilesCount/r.players)
	}
	total := 0
	for _, n := range r.p.LeftTiles34 {
		total += n
	}
	limit = min(limit, total)
	if limit < 3 {
		return
	}
	s.table, s.risk, s.limit, s.depth = r, d, limit, 3
	s.open = r.p.IsNaki()
	var root position
	for t, n := range r.p.HandTiles34 {
		root.tiles[t] = uint8(n)
	}
	for suit, n := range r.red {
		root.red[suit] = uint8(n)
	}
	for _, t := range r.p.DiscardTiles {
		root.river |= 1 << t
	}
	for _, t := range r.p.DoraTiles {
		s.dora[t]++
	}
	for t, n := range r.p.LeftTiles34 {
		s.unseen[t] = uint8(n)
		for range n {
			s.deck[s.total] = uint8(t)
			s.total++
		}
	}
candidateLoop:
	for _, c := range options {
		if s.n == maxChoices {
			break
		}
		if c.shanten != best.shanten || !c.viable() {
			continue
		}
		// Never replace a common safe discard with an exposed tile.
		if best.discard >= 0 && d.safe[best.discard] && !d.safe[c.discard] {
			continue
		}
		// Equal-count honors cannot form runs. When exchanging them leaves
		// the shape symmetric, a lucky draw of one specific wind must not
		// overrule a better yaku, dora or safety choice. Keep one path.
		if t := c.discard; t >= 27 {
			for _, prev := range s.choices[:s.n] {
				u := prev.discard
				if u >= 27 && root.tiles[t] == root.tiles[u] && s.unseen[t] == s.unseen[u] &&
					(root.river>>t)&1 == (root.river>>u)&1 && s.dora[t] >= s.dora[u] &&
					r.releasePriority(t) <= r.releasePriority(u) && d.risk[t] >= d.risk[u] {
					continue candidateLoop
				}
			}
		}
		pos := root
		pos.shanten, pos.live = c.shanten, c.count
		if c.discard >= 0 {
			pos.discard(c.discard)
		}
		s.choices[s.n], s.initial[s.n] = c, pos
		s.n++
	}
}

// One unit of work is a single simulated draw for all candidates. Never
// publish a partially explored layer or compare different sample sizes.
func (s *search) step() bool {
	i := s.cursor
	if i == len(s.paths) {
		if cap(s.paths) == 0 {
			s.paths = make([]trajectory, 0, widths[maxDepth])
		}
		s.paths = s.paths[:i+1]
		s.startPath(i, &s.paths[i])
	}
	p := &s.paths[i]
	s.advancePath(p)
	if p.played == s.depth {
		s.cursor++
	}
	return s.cursor == widths[s.depth]
}

func (s *search) result() advice {
	// Pair differences on the same draws to reduce sampling noise. Require
	// a margin over both the two-draw ranking (including current risk) and
	// the estimated standard error before changing the first discard.
	var gain, delta, squares [maxChoices]int
	var ready [maxChoices]int
	for j := range s.cursor {
		p := &s.paths[j]
		baseline := 0
		for i := range s.n {
			h := &p.hands[i]
			value := h.utility
			if h.shanten == 0 {
				ready[i]++
			} else {
				value += min(45, 100*h.live/max(1, s.total-s.depth))
			}
			if i == 0 {
				baseline = value
			}
			diff := value - baseline
			delta[i] += diff
			squares[i] += diff * diff
			gain[i] += s.initial[i].shanten - h.shanten
		}
	}
	best := 0
	margin := 0.0
	n := float64(s.cursor)
	choices := s.choices
	for i := 1; i < s.n; i++ {
		mean := float64(delta[i]) / n
		stderr := math.Sqrt(max(0, float64(squares[i])/n-mean*mean) / (n - 1))
		gap := (choices[0].score - choices[i].score) / max(1, choices[0].score)
		edge := mean - 2*stderr - 45*gap
		if edge > margin {
			best, margin = i, edge
		}
	}
	choices[0], choices[best] = choices[best], choices[0]
	a := s.table.describe(advice{Context: s.context}, s.risk, choices[:s.n])
	a.Depth, a.Samples = s.depth, s.cursor
	if ready[best] > 0 {
		a.Note = fmt.Sprintf("%d 摸内听牌约 %.0f%% · %d 组", s.depth, 100*float64(ready[best])/n, s.cursor)
	} else {
		a.Note = fmt.Sprintf("%d 摸推演 · 平均降 %.1f 向听", s.depth, float64(gain[best])/n)
	}
	return a
}

// Empty bytes mean a partial layer. nil ends a stale or cancelled job.
// Go uses a monotonic deadline, independent of Android's clock epoch.
func resume(ticket int64, budget time.Duration) (out []byte) {
	mu.Lock()
	defer mu.Unlock()
	if ticket == 0 || pending.ticket != ticket {
		return nil
	}
	defer func() {
		if recover() != nil {
			pending.reset()
			out = nil
		}
	}()
	if budget <= 0 {
		pending.reset()
		return nil
	}
	deadline := time.Now().Add(min(maxSlice, budget))
	for time.Now().Before(deadline) {
		if pending.step() {
			result := pending.result()
			if pending.depth >= pending.limit {
				pending.reset()
			} else {
				result.Ticket = ticket
				pending.depth++
				pending.cursor = 0
			}
			return marshal(result)
		}
	}
	return []byte{}
}
