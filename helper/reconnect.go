package main

// During an in-game reconnect the server can send only the missing actions.
// Keep one in-memory hand, hidden from the UI until the sequence is complete.
// A real game boundary replaces the round, including any buffered tail.
type recovery struct {
	base    round
	rows    map[int]action
	through int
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

func (q *recovery) cursor(a action) {
	base := &q.base
	// A client that did not expose ActionPrototype headers still tells the
	// server the first step it needs in ReqSyncGame.
	if base.step == 0 && a.Since != nil && *a.Since > 0 {
		base.step = *a.Since - 1
	}
	if base.step > 0 || len(a.Actions) > 0 {
		q.through = max(q.through, a.Step-1)
	}
}

func (r *round) catchUp(a action) {
	r.pause()
	q := r.recovery
	if q == nil {
		return
	}
	q.cursor(a)
	base := &q.base
	if len(a.Actions) == 0 {
		// An empty successful reply means nothing was missed. A cursor
		// beyond the next step is evidence of a gap, even on an empty reply.
		if len(q.rows) == 0 && q.through <= base.step {
			*r = *base
		}
		return
	}
	if base.step == 0 && (a.Since == nil || *a.Since != 1) {
		return
	}
	if len(a.Actions) > 1024 {
		return
	}
	before := base.step
	// Response cursors refer to the next action. Live callbacks may race
	// ahead of a replay. Only consume the consecutive prefix, exactly once.
	for _, v := range a.Actions {
		if v.Step <= 0 || v.Step-base.step > 1024 {
			return
		}
		if v.Step > base.step {
			q.rows[v.Step] = v
		}
	}
	for {
		next, ok := q.rows[base.step+1]
		if !ok {
			break
		}
		delete(q.rows, next.Step)
		base.apply(next)
		if base.p == nil {
			*r = *base
			return
		}
	}
	if len(q.rows) == 0 && base.step >= q.through && (base.step > before || a.Name == "restore") {
		*r = *base
	}
}
