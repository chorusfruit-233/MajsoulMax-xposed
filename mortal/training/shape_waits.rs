// Included in the training copy of state/agent_helper.rs only.
// Count unseen copies of each possible ron tile individually. In particular
// an open hand may have yaku on just one side of a two-sided wait.
impl PlayerState {
    pub(crate) fn visible_ron_waits(&self) -> (u8, u8) {
        if self.shanten != 0 || self.at_furiten {
            return (0, 0);
        }
        let mut copies = 0;
        let mut types = 0;
        for (i, &wait) in self.waits.iter().enumerate() {
            if !wait || (1..8).contains(&i) || self.tiles_seen[i] == 4 {
                continue;
            }
            let mut tehai = self.tehai;
            tehai[i] += 1;
            let calc = AgariCalculator {
                tehai: &tehai,
                is_menzen: self.is_menzen,
                chis: &self.chis,
                pons: &self.pons,
                minkans: &self.minkans,
                ankans: &self.ankans,
                bakaze: self.bakaze.as_u8(),
                jikaze: self.jikaze.as_u8(),
                winning_tile: i as u8,
                is_ron: true,
            };
            // A declaration has already been made when the discard is played.
            // This describes the wait, not whether the declaration survives.
            if self.riichi_declared[0] || calc.has_yaku() {
                copies += 4 - self.tiles_seen[i];
                types += 1;
            }
        }
        (copies, types)
    }
}
