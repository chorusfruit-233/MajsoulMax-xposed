package main

import "math/bits"

// A route stores the number of missing tiles and the union of all tiles
// that reduce it. We never need more than 14 missing tiles or 34 bits.
// Independent suits have disjoint masks, so adding two routes combines them.
type route uint64

const (
	costUnit    route  = 1 << 34
	unreachable route  = 31 * costUnit
	terminals   uint64 = 0x101 | 0x101<<9 | 0x101<<18 | 0x7f<<27
)

func (r route) mask() uint64 { return uint64(r & (costUnit - 1)) }
func (r route) shanten() int { return int(r/costUnit) - 1 }

func better(a, b route) route {
	if a/costUnit == b/costUnit {
		return a | b
	}
	return min(a, b)
}

// Index 2*m+p describes exactly m melds and p pairs. At a rank we can
// start runs, a triplet or a pair, and must finish all previously started
// runs. Reject targets containing five copies, even if the fifth tile would
// appear to improve a hand. This also handles four identical honors.
type profile [10]route

type rankState struct {
	slot, due, next int
}

type edge struct {
	src, dst, need uint8
}

// Precompute the finite set of transitions once, not a multi-megabyte
// database of all possible hands. States 0..9 have no runs outstanding.
func transitions() (runs, plain []edge) {
	states := make([]rankState, 10)
	for i := range states {
		states[i].slot = i
	}
	index := func(s rankState) uint8 {
		for i, t := range states {
			if t == s {
				return uint8(i)
			}
		}
		states = append(states, s)
		return uint8(len(states) - 1)
	}
	for i := 0; i < len(states); i++ {
		s := states[i]
		for start := 0; start <= 4-s.slot/2; start++ {
			for extra, n := range [...]int{0, 2, 3} {
				need := s.due + start + n
				k := s.slot + 2*start + extra
				if need > 4 || k >= 10 || (extra == 1 && s.slot%2 == 1) {
					continue
				}
				e := edge{uint8(i), index(rankState{k, s.next + start, start}), uint8(need)}
				runs = append(runs, e)
				if start == 0 {
					plain = append(plain, e)
				}
			}
		}
	}
	if len(states) > 70 {
		panic("too many suit states")
	}
	return
}

var withRuns, withoutRuns = transitions()

// Each digit is a rank count in base five. Every target contributes
// max(0,target-owned) at this rank. Keep all tied best paths, including
// structurally winning tiles with zero unseen copies (needed for furiten).
func solveSuit(code int, honors bool) [10]uint16 {
	const inf = uint16(31 << 9)
	var a, b [70]uint16
	cur, next := &a, &b
	for i := 1; i < len(a); i++ {
		cur[i] = inf
	}
	n := 9
	if honors {
		n = 7
	}
	for rank := 0; rank < n; rank++ {
		edges := withoutRuns
		if !honors && rank < 7 {
			edges = withRuns
		}
		owned := code % 5
		code /= 5
		var add [5]uint16
		for j := owned + 1; j <= 4; j++ {
			add[j] = uint16((j-owned)<<9 | 1<<rank)
		}
		for i := range next {
			next[i] = inf
		}
		for _, e := range edges {
			v := cur[e.src] + add[e.need]
			old := next[e.dst]
			if v>>9 == old>>9 {
				next[e.dst] = old | v
			} else if v < old {
				next[e.dst] = v
			}
		}
		cur, next = next, cur
	}
	return [10]uint16(cur[:10])
}

// Direct-mapped and bounded. The process entry point serializes analysis.
// Only mathematical suit shapes are cached, never rivers, counts or scores.
type suitEntry struct {
	key  uint32
	data [10]uint16
}

type suitCache [1 << 15]suitEntry

func (cache *suitCache) entry(suit, code int) *suitEntry {
	key := uint32(code + 1)
	if suit == 3 {
		key += 1 << 21
	}
	e := &cache[(key*2654435761)>>(32-15)]
	if e.key != key {
		e.data = solveSuit(code, suit == 3)
		e.key = key
	}
	return e
}

func (cache *suitCache) finish(suit, code int, rest *profile, melds int) route {
	e := cache.entry(suit, code)
	best := unreachable
	k := 2*melds + 1
	for j := 0; j <= k; j++ {
		v := e.data[j]
		path := rest[k-j] + route(v>>9)*costUnit
		if path/costUnit <= best/costUnit {
			best = better(best, path|route(v&511)<<(9*suit))
		}
	}
	return best
}

func (cache *suitCache) lookup(suit, code int) profile {
	e := cache.entry(suit, code)
	var out profile
	for i, v := range e.data {
		out[i] = route(v>>9)*costUnit | route(v&511)<<(9*suit)
	}
	return out
}

var shapes suitCache

// Use both pair placements, never two pairs in the regular hand.
func join(a, b *profile, melds int) profile {
	var out profile
	for k := 0; k <= 2*melds; k += 2 {
		plain, pair := unreachable, unreachable
		for j := 0; j <= k; j += 2 {
			plain = better(plain, a[j]+b[k-j])
			pair = better(pair, a[j+1]+b[k-j])
			pair = better(pair, a[j]+b[k-j+1])
		}
		out[k], out[k+1] = plain, pair
	}
	return out
}

func complete(a, b *profile, melds int) route {
	best := unreachable
	k := 2*melds + 1
	for j := 0; j <= k; j++ {
		best = better(best, a[j]+b[k-j])
	}
	return best
}

var power = [...]int{1, 5, 25, 125, 625, 3125, 15625, 78125, 390625}

type hand struct {
	code           [4]int
	present, pairs uint64
	melds          int // concealed groups still needed
}

func newHand(tiles []int, open int) hand {
	h := hand{melds: 4 - open}
	for t, n := range tiles {
		h.code[t/9] += n * power[t%9]
		if n > 0 {
			h.present |= 1 << t
		}
		if n >= 2 {
			h.pairs |= 1 << t
		}
	}
	return h
}

func (h hand) remove(t, n int) hand {
	h.code[t/9] -= power[t%9]
	if n == 1 {
		h.present &^= 1 << t
	}
	if n == 2 {
		h.pairs &^= 1 << t
	}
	return h
}

func (h hand) add(t int) hand {
	h.code[t/9] += power[t%9]
	h.pairs |= h.present & (1 << t)
	h.present |= 1 << t
	return h
}

func (h hand) special(normal route) route {
	if h.melds != 4 {
		return normal
	}
	missingKinds := max(0, 7-bits.OnesCount64(h.present))
	singles := h.present &^ h.pairs
	pairWait := singles
	if missingKinds > 0 {
		pairWait |= uint64(costUnit-1) &^ h.present
	}
	chiitoi := route(7-bits.OnesCount64(h.pairs)+missingKinds)*costUnit | route(pairWait)
	dist := 13 - bits.OnesCount64(h.present&terminals)
	wait := terminals &^ h.present
	if h.pairs&terminals == 0 {
		dist++
		wait = terminals
	}
	kokushi := route(dist)*costUnit | route(wait)
	return better(better(normal, chiitoi), kokushi)
}

func (h hand) profiles() [4]profile {
	var p [4]profile
	for i, code := range h.code {
		p[i] = shapes.lookup(i, code)
	}
	return p
}

func (h hand) solve() route {
	p := h.profiles()
	a, b := join(&p[0], &p[1], h.melds), join(&p[2], &p[3], h.melds)
	return h.special(complete(&a, &b, h.melds))
}
