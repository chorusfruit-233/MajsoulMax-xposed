package main

import (
	"reflect"
	"slices"
)

// A hand in recovery is hidden until every known gap is filled. Newer
// callbacks may reach us before either the request cursor or its reply.
type recovery struct {
	base    round
	rows    map[int]action
	through int  // highest step known to be required
	missing bool // failed input at an unknown cursor, an empty ACK cannot repair it
}

func (r *round) pause() {
	if r.recovery != nil {
		return
	}
	if r.p == nil {
		*r = round{status: outOfSync}
		return
	}
	held := &recovery{base: *r, rows: make(map[int]action)}
	*r = round{status: outOfSync, recovery: held}
}

// advance mutates counters and may upgrade a pon before discovering an
// invalid tile count. Apply a candidate on a private copy before committing.
func (r round) candidate() round {
	c := r.analysisCopy()
	c.p.Melds = slices.Clone(c.p.Melds)
	c.p.DoraTiles = slices.Clone(c.p.DoraTiles)
	c.indicators = slices.Clone(c.indicators)
	// History and individual meld tile lists are append-only. The previous
	// slice lengths stay unchanged if this attempt is rejected.
	return c
}

func (r *round) anchored() bool { return r.step > 0 || r.zeroStep }

func (r *round) anchor(next int) {
	if next > 0 {
		r.step, r.zeroStep = next-1, next == 1
	}
}

func (q *recovery) cursor(a action) {
	if a.Since != nil && *a.Since > 0 {
		if !q.base.anchored() {
			q.base.anchor(*a.Since)
		}
		q.through = max(q.through, *a.Since-1)
	}
	if a.Step > 0 {
		q.through = max(q.through, a.Step-1)
	}
}

// Without a sequence number, require a visible hand transition. A counter
// alone is never used to jump across a missing discard or replacement draw.
func (r *round) follows(v action) bool {
	last := r.last
	switch v.Name {
	case "draw":
		return v.Left != nil && *v.Left == r.p.LeftDrawTilesCount-1 && v.Seat == r.nextSeat &&
			(last.name == "discard" || last.name == "kan" || last.name == "north" ||
				last.name == "meld" && last.seat == r.nextSeat || last.name == "" && r.drawn == "")
	case "discard", "kan", "north":
		return last.seat == v.Seat && (last.name == "draw" || last.name == "start" || last.name == "meld" && r.nextSeat != v.Seat) ||
			last.name == "" && v.Seat == r.me && r.drawn != ""
	case "meld":
		if last.name == "discard" && len(v.Froms) == len(v.Tiles) {
			for i, from := range v.Froms {
				if from == last.seat && v.Tiles[i] == last.tile {
					return true
				}
			}
		}
	case "reach":
		return last.name == "discard" && last.seat == v.Seat
	}
	return false
}

// Do not discard a confirmed hand just because a newer update is
// malformed. Require a verified replacement, even after an empty reply.
func (r *round) missing() {
	r.pause()
	if q := r.recovery; q != nil {
		if q.base.anchored() {
			q.through = max(q.through, q.base.step+1)
		} else {
			q.missing = true
		}
	}
}

func (q *recovery) drain() bool {
	base := &q.base
	if !base.anchored() {
		return false
	}
	before := base.step
	for number := range q.rows {
		if number <= base.step {
			delete(q.rows, number)
		}
	}
	for {
		next, ok := q.rows[base.step+1]
		if !ok {
			break
		}
		trial := base.candidate()
		trial.apply(next)
		if trial.p == nil {
			// The same step can later be resent with corrected data.
			break
		}
		delete(q.rows, next.Step)
		*base = trial
	}
	return base.step > before
}

func (r *round) catchUp(a action) {
	r.pause()
	q := r.recovery
	if q == nil || len(a.Actions) > 1024 {
		return
	}
	// An empty successful enter reply can establish the first cursor.
	// It cannot clear a previously observed gap or a failed update.
	if a.Name == "resume" && a.Since == nil && !q.base.anchored() &&
		len(q.rows) == 0 && q.through == 0 && !q.missing {
		q.base.anchor(a.Step)
	}
	q.cursor(a)
	base := &q.base
	rows := a.Actions
	if len(rows) > 0 && a.Name == "restore" && reflect.DeepEqual(base.unsequenced, rows) && q.through <= base.step && len(q.rows) == 0 && !q.missing {
		*r = *base
		return
	}
	// A headerless interval with a known start/end has an exact ordinal
	// for each row. Do not compress holes in a numbered or partial batch.
	first := 0
	if a.Since != nil && *a.Since > 0 {
		first = *a.Since
	} else if a.Name == "restore" && a.Step > len(rows) {
		first = a.Step - len(rows)
	}
	advanced := false
	for i, v := range rows {
		if v.Step == 0 && first > 0 && (a.Step == 0 || first+len(rows) == a.Step) {
			v.Step = first + i
		}
		if !base.anchored() && v.Step > 0 && base.follows(v) {
			base.anchor(v.Step)
		}
		if v.Step <= 0 {
			// A late live callback with no header cannot cover a known gap
			// on its own unless it is the immediate, legal continuation.
			advanced = q.drain() || advanced
			if !base.follows(v) {
				r.missing()
				return
			}
			if !base.anchored() {
				if len(q.rows) > 0 || q.through > 0 {
					return
				}
				next := base.candidate()
				next.apply(v)
				if next.p == nil {
					r.missing()
					return
				}
				*base, advanced = next, true
				continue
			}
			v.Step = base.step + 1
		}
		if base.anchored() && v.Step <= base.step {
			continue
		}
		if v.Step > base.step+1024 && base.anchored() || len(q.rows) >= 1024 {
			return
		}
		q.rows[v.Step] = v
		q.through = max(q.through, v.Step)
	}
	advanced = q.drain() || advanced
	if advanced {
		q.missing = false
	}
	if len(q.rows) == 0 && !q.missing && base.step >= q.through && (advanced || a.Name == "restore" || a.Name == "resume") {
		if advanced && a.Name == "restore" && first == 0 && len(rows) > 0 && rows[0].Step == 0 {
			base.unsequenced = rows
		}
		*r = *base
	}
}

// A reply can contain a snapshot, a complete replay, an incremental tail,
// or a combination. An unusable snapshot must not destroy a usable tail.
func (r *round) rebuild(a action) {
	if len(a.Actions) > 1024 {
		r.pause()
		return
	}
	for i := len(a.Actions) - 1; i >= 0; i-- {
		switch a.Actions[i].Name {
		case "end", "unsupported":
			r.apply(a.Actions[i])
			return
		case "start":
			a.Actions = a.Actions[i:]
			i = 0
		}
	}
	full := len(a.Actions) > 0 && a.Actions[0].Name == "start"
	if !full && a.Snapshot == nil && len(a.Actions) > 0 {
		r.catchUp(a)
		return
	}
	next := r.restore(a)
	if next.p == nil {
		if next.recovery != nil {
			*r = next
			r.recovery.cursor(a)
			return
		}
		if !full && len(a.Actions) > 0 {
			a.Snapshot = nil
			r.catchUp(a)
			return
		}
		r.missing()
		return
	}
	if !next.anchored() {
		next.anchor(a.Step)
	}
	q := r.recovery
	old := r
	if q != nil {
		old = &q.base
	}
	sameTable := old.p != nil && old.players == next.players && old.me == next.me &&
		old.dealer == next.dealer && old.p.RoundWindTile == next.p.RoundWindTile
	sameOrigin := sameTable && slices.Equal(old.origin, next.origin)
	// A duplicate of the same replay can arrive after live play resumed.
	// A lower cursor alone cannot identify the hand (a dealer can repeat).
	if sameOrigin && next.anchored() && old.step > next.step && a.Step <= old.step+1 &&
		old.p.LeftDrawTilesCount <= next.p.LeftDrawTilesCount {
		if q != nil {
			r.catchUp(action{Name: "resume"})
		}
		return
	}
	// A snapshot does not contain event order. Keep the verified history
	// only if the visible position and cursor agree.
	if !full && old.samePosition(&next) && len(old.history) > 0 {
		next = *old
	}
	// Preserve a live numbered tail that overtook a matching checkpoint.
	if q != nil && sameTable && (!full || sameOrigin) && next.anchored() && next.step >= old.step {
		q.base, q.missing = next, false
		r.catchUp(action{Name: "resume", Step: a.Step})
		return
	}
	*r = next
	if a.Step > next.step+1 {
		r.pause()
		r.recovery.cursor(a)
	}
}

func (r *round) samePosition(n *round) bool {
	if r.p == nil || !r.anchored() || !n.anchored() || r.step != n.step ||
		r.players != n.players || r.me != n.me || r.dealer != n.dealer || r.nextSeat != n.nextSeat ||
		r.p.RoundWindTile != n.p.RoundWindTile || r.p.LeftDrawTilesCount != n.p.LeftDrawTilesCount ||
		r.p.NukiDoraNum != n.p.NukiDoraNum || r.red != n.red || r.p.IsRiichi != n.p.IsRiichi ||
		r.furiten != n.furiten || r.lowScore != n.lowScore ||
		!slices.Equal(r.p.HandTiles34, n.p.HandTiles34) || !slices.Equal(r.p.LeftTiles34, n.p.LeftTiles34) ||
		!slices.Equal(r.p.DiscardTiles, n.p.DiscardTiles) || !slices.Equal(r.indicators, n.indicators) ||
		!reflect.DeepEqual(r.p.Melds, n.p.Melds) {
		return false
	}
	for i, p := range r.rivals {
		if p.turns != n.rivals[i].turns || p.ready != n.rivals[i].ready || p.safe != n.rivals[i].safe {
			return false
		}
	}
	return true
}
