package main

import (
	"fmt"
	"math"
	"time"
)

const (
	sampleBatch = 64
	maxSamples  = 512
	maxChoices  = 4
	maxSlice    = 2 * time.Millisecond
)

type search struct {
	ticket               int64
	context              string
	table                *round
	risk                 danger
	choices              [maxChoices]candidate
	initial              [maxChoices]position
	unseen               [34]uint8
	deck                 [136]uint8
	dora                 [34]int
	open                 bool
	n, total, limit      int
	depth, cursor, width int
	paths                []trajectory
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
	limit := r.remainingDraws()
	total := 0
	for _, n := range r.p.LeftTiles34 {
		total += n
	}
	limit = min(limit, total)
	if limit < 3 {
		return
	}
	s.table, s.risk, s.limit, s.depth, s.width = r, d, limit, 3, sampleBatch/2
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
		if c.shanten != best.shanten || !c.viable() || best.path != "" && c.path == "" {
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
			s.paths = make([]trajectory, 0, maxSamples)
		}
		s.paths = s.paths[:i+1]
		s.startPath(i, &s.paths[i])
	}
	p := &s.paths[i]
	s.advancePath(p)
	if p.played == s.depth {
		s.cursor++
	}
	return s.cursor == s.width
}

// First extend a small, paired set of trajectories to the wall. Only
// then widen the completed forecast, without replaying earlier paths.
func (s *search) nextLayer() bool {
	if s.depth < s.limit {
		s.depth++
		s.cursor = 0
		s.width = sampleBatch
		return true
	}
	if s.width == maxSamples {
		return false
	}
	s.width = min(maxSamples, 2*s.width, s.width+sampleBatch)
	return true
}

// Score differences on the exact same draws. Comparing only against
// the original favorite can let noise decide between two challengers.
type pairedScores struct {
	sum, squares int64
}

func (p *pairedScores) add(diff int) {
	d := int64(diff)
	p.sum += d
	p.squares += d * d
}

func (p pairedScores) favors(challenger, leader candidate, n float64) bool {
	mean := float64(p.sum) / n
	stderr := math.Sqrt(max(0, float64(p.squares)/n-mean*mean) / (n - 1))
	gap := (leader.score - challenger.score) / max(1, leader.score)
	return mean > 2*stderr+45*gap
}

func (s *search) result() advice {
	var scores [maxChoices][maxChoices]pairedScores
	var gain, ready, won [maxChoices]int
	for j := range s.cursor {
		p := &s.paths[j]
		var values [maxChoices]int
		for i := range s.n {
			h := &p.hands[i]
			value := h.utility
			if h.shanten == 0 {
				ready[i]++
				if h.won {
					won[i]++
				}
			} else if s.depth < s.limit {
				// On the last draw there is no future improvement to credit.
				value += min(45, 100*h.live/max(1, s.total-s.depth))
			}
			values[i] = value
			for k := range i {
				scores[i][k].add(value - values[k])
			}
			gain[i] += s.initial[i].shanten - h.shanten
		}
	}
	best := 0
	n := float64(s.cursor)
	choices := s.choices
	for i := 1; i < s.n; i++ {
		if scores[i][0].favors(choices[i], choices[0], n) &&
			(best == 0 || scores[i][best].favors(choices[i], choices[best], n)) {
			best = i
		}
	}
	choices[0], choices[best] = choices[best], choices[0]
	a := s.table.describe(advice{Context: s.context}, s.risk, choices[:s.n])
	a.Depth, a.Samples = s.depth, s.cursor
	if ready[best] > 0 {
		a.Note = fmt.Sprintf("%d 摸内听牌约 %.0f%% · 自摸约 %.0f%%", s.depth, 100*float64(ready[best])/n, 100*float64(won[best])/n)
	} else {
		a.Note = fmt.Sprintf("%d 摸推演 · 平均降 %.1f 向听", s.depth, float64(gain[best])/n)
	}
	if s.depth == s.limit {
		a.Forecast = fmt.Sprintf("已推演至流局 · %d 组", s.cursor)
	} else {
		a.Forecast = fmt.Sprintf("预计还可摸 %d 次 · %d 组", s.limit, s.cursor)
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
			if pending.nextLayer() {
				result.Ticket = ticket
			} else {
				pending.reset()
			}
			return marshal(result)
		}
	}
	return []byte{}
}
