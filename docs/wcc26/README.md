# WCC 2026: where Endspiel disagrees with Stockfish

Positions from the World Chess Championship 2026 (Sindarov – Gukesh), followed
live on [thilo.dev/wcc26](https://thilo.dev/wcc26/) with Endspiel 2.4.1-dev
[b5f7edc4d4], where Endspiel's evaluation, best move, live lines or the site's
move marks (`?!`, `?`, `??`, from Endspiel's win/draw/loss estimate) disagree
with Stockfish 19. One EPD file per game: 33 positions from games 6, 8, 9 and
10 (game 7 had none).

## Fields

- `bm`: Stockfish 19's best move.
- `c0`: the game, its result, and the move the position comes after.
- `c1`: Stockfish's score in cp **from White's view**, depth, best move and line
  (30 s, 2 threads, 512 MB hash, Syzygy).
- `c2`: Endspiel's, searched the same way, and the eval the site stored.
- `c3`: the kind of disagreement:
  - `eval`: |Endspiel − SF| > 50 cp, not both decided the same way
    (`eval+move`: different best moves too);
  - `scale`: a decided position (both 1.5–8 pawns for the same side) where
    Endspiel's score is under 60% of SF's;
  - `move`, `live-lines` (game 6 only, chosen by hand): a best move or a
    MultiPV ranking that SF contradicts;
  - `mark: false`: the move *from* this position got an error mark on the
    site (or would have under its old 0.07 threshold; never for Endspiel's own
    first choice), but costs under 30 cp by SF;
  - `mark: missed`: the move from this position costs at least 70 cp by SF in
    a position not yet decided, and got no mark.

Games 8–10 come from a script that searches every position from ply 10 on with
both engines and keeps those above; game 6 was chosen by hand from the live
game.

## Findings

1. **King attacks are underrated.** Game 6, after 21. Qe2: SF has
   21... Rc8 at −1.72 (Black much better: a knight sacrifice on b2 against the
   king), Endspiel −0.71, and it rates Rc8, Nac4 and Nbc4 all alike
   (SF: Rc8 +2.08, Nac4 +0.20, Nbc4 +0.10 for Black). Its expectation for
   White only drops once the sacrifice is on the board. Game 9, from
   21. hxg6 to 24... Ra5: White's attack down the h-file, SF +2.2 to +3.0,
   Endspiel +1.1 to +1.4, the same best moves throughout. Neither is a search
   change away: on game 6 no single pruning rule found Rc8 consistently;
   loosening any helped a little on average, so the cause is overall
   selectivity plus an eval too optimistic for the defender.
2. **Real errors go unseen.** Game 10: by SF, 23... Qe5 cost Black 79 cp
   (+0.30 → +1.09) and 25. f4 gave it back (+1.17 → +0.34). Endspiel rated
   both positions about +0.5 to +0.8 and marked neither.
3. **False error marks.** The site marks a move by the drop in the mover's
   expected score between the search before it and the search after it.
   Six positions here are marks SF does not share:
   game 8 14. O-O-O (14 points by Endspiel, 29 cp by SF), game 9 15... a5
   and 25... Nh5, game 10 29... Nd8 and 30. Bc4 (Endspiel 0.00 → +0.49 → 0.00
   through 30. f6 gxf6 31. Bxb7, SF 0.00 throughout) and 39... gxf6 (Endspiel
   gave Black 28% wins before it, SF 0.00). The site now needs 4 points more
   for a mark between two searches (11 / 19 / 34), which drops the noise
   cases (Nd8, Bc4) but not the misjudged positions.
4. **The win/draw/loss model is far less drawish than SF's.** Over the 307
   positions of games 7–10 searched by both engines: at |cp| < 25 Endspiel
   says 91.4% draws, SF 98.4%; at 25–60 cp 81.1% against 94.3%. So the same
   eval change moves Endspiel's expected score about twice as much (+0.49 is
   57% for Endspiel, +0.42..+0.56 is 53–55% for SF), and a swing of the eval
   between two searches becomes a mark. The model was fitted on 30+0.3
   self-play, more decisive than classical games between top players.
5. **Decided positions are scaled down.** Same best moves, Endspiel's
   advantage about half SF's (game 6 plies 45–50; game 9 30... e5 to
   31... exd4, +1.9..+2.2 against +3.5..+4.1).

## Using it

Search each position (30 s, 2 threads, as above) and compare with `c1`: an
eval or net change that helps should move Endspiel's score toward SF's on the
`eval` and `scale` positions, and on the `mark` positions shrink (false) or
grow (missed) the drop between the position and the one after the move.
Strength is still decided by SPRT and the promotion gate (`AGENTS.md`).
