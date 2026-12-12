<img src="src/kitshot/web/static/kitshot.svg" alt="" width="88" align="right">

# Kitshot

Kitshot is a Windows desktop app that gives Football Manager 27 players,
staff and journalists portraits, as photos or as anime illustrations. It reads a copy of
the save, draws on a local GPU and publishes a graphics pack the game can load.

## Engineering Highlights

| Engineering challenge | Implementation | Measured result |
|---|---|---|
| [Fit SDXL inference in 8 GiB](src/kitshot/render/quantise.py) | Store the UNet’s linear-layer weights in INT8. Keep text encoders and the quality tagger in system RAM between uses. | On an RTX 4080, peak VRAM reserved by PyTorch fell from **10.95 to 6.88 GiB** for a full-quality portrait and from **11.82 to 7.70 GiB** for a reference-guided redraw. |
| [Load a 6B photo model on a 16 GB PC](src/kitshot/render/zimage.py) | Build Z-Image-Turbo’s transformer tensor by tensor from its fp32 files straight onto the GPU, storing block layers in 4-bit NF4. Convert the text encoder to INT8 before the transformer loads. | Peak system RAM while loading fell from **12.2 to 4.3 GiB**, and load time from **20.3 to about 13.5 s**, with byte-identical pictures. |
| [Keep the UI responsive during save reads](src/kitshot/runtime/sync_process.py) | Move save parsing and database sync from a thread in the desktop app to a child process with its own Python interpreter. | During a 320 MB save sync under WSL2, 90th-percentile latency fell on both the Players page (**1,272 → 77 ms**) and the status endpoint (**2,021 → 153 ms**). |
| [Speed up portrait publishing with Rust](native/src/portrait.rs) | A PyO3 extension releases Python’s GIL and uses Rayon to resize and encode multiple PNGs in parallel. | Republishing a 58-portrait pack took **6.4 s**, down from **57.0 s** (**8.9× faster**), with identical FM portrait mappings. |
| [Read club kits from FM27's own database](src/kitshot/datasource/game_kits.py) | Walk the game's 100,432-row club table and its kit table to their last byte, join rows by position, and turn each home shirt's template and colours into kit words; any byte out of place turns the source off. | Clubs of the four big leagues drawn in their own kit rose from **58 to 89 of 89**, with a pattern from **2 to 46**. LaLiga's 23 had only the neutral fallback before. |
| [Query a SQLite catalogue of 181,315 people](src/kitshot/persistence/player_queries.py) | Select the 100 IDs for the requested page before joining their details. For the Review filter, find matching jobs once. | Median time for the first page including its count fell from **136 to 52 ms**. With the Review filter, it fell from **155 to 23 ms**. |

<p align="center">
  <img src="docs/images/hero.jpg" alt="Four generated portraits of made-up players in football kits: two photos of men, then two anime women" width="760">
  <br>
  <sub>Four made-up test players: photos by Z-Image-Turbo and RealVisXL, then anime by Animagine XL 4.0.</sub>
</p>

## The problem

Football Manager invents new players every season. Fans call them *newgens*. They arrive
with no photo. A few seasons in, your league is full of faceless
wonderkids, and so is your own academy.

You *can* give them faces by hand: find a picture, name it after the player's ID, add a
line to `config.xml` and reload the skin. That's fine for one player and a chore for
hundreds. It also never ends, because the game keeps making more.

So this tool does the chore:

1. **It reads the save.** It copies your newest save and reads every player, club, CA
   and PA from the copy.
2. **It picks who matters.** You don't look at 20,000 players. You look at your squad,
   your league rivals and the stars. The tool finds your league in the save, picks the
   best players in it and in the leagues around it, and skips everyone else. The picks
   follow your club up and down the divisions, so there are no numbers to retune.
3. **It draws on your GPU.** Each player gets a portrait in their club's kit, photo or
   anime, made on your own graphics card.
4. **It publishes.** It writes the pictures and a `config.xml` into FM27's graphics
   folder. Press *Reload Skin* in FM27 and the faces appear.

## Portrait features

- **Portrait style.** In Settings → Appearance and style, choose a photo model (RealVisXL
  or Z-Image-Turbo) or anime (Animagine XL) for Players. Staff and Journalists follow Players
  by default and can each use a different model. Personal assistants and press officers follow
  Staff. These choices apply to future draws, including queued portraits. The player and shared
  staff/media gender settings follow the game by default and can each force male or female
  portraits. Choose a head-and-shoulders portrait or varied framing for future pictures.
- **Use your own portrait.** Drop a JPEG, PNG or WebP onto a portrait in Players, or find
  someone by name or FM ID. Position the square crop, preview it at thumbnail size and
  optionally remove the background. Saving publishes the PNG and its FM mappings immediately.
  The custom photo stays locked through redraws and aging. Remove it to resume the player's
  usual generation rules. If FM27 is open, reload the skin once after your edits.
- **Studio or transparent background.** Choose Cutout and click Download to install the
  optional background removal model (about 89 MB). New portraits can then publish with a
  transparent background. To convert existing portraits in the active career, use the batch
  button showing the eligible count. The studio masters stay available. Advanced → Quality
  offers square and 3:4 shapes with either background.
- **A queue instead of brute force.** The GPU is shared with the game, so the tool spends
  it where you'll look. Detailed pictures (your club and the very best) get the best of 3
  tries plus a detail pass. Light pictures (the rest of your league) get one try.
  Everyone else gets nothing.
- **Picks that measure your league.** Instead of fixed CA and PA numbers, the tool takes
  the top few percent of your league, the league above and the continental cups your club
  plays in. The same settings work in the Premier League and the sixth tier.
- **Faces that grow up.** Each player gets a saved *character sheet* (hair, eyes, skin,
  accessory and so on). When a tracked player changes club or gets older, the tool
  re-draws them from the same sheet. On an eligible Animagine or RealVisXL redraw, a current
  portrait with the same model and gender also supplies a face crop through **IP-Adapter**.
  The result is the same person in a new kit, a bit older.
  On supported FM27 saves, a new sheet draws from the player's in-game hair colour and
  skin tone. **New face** cycles through eight nearby hair shades in a player-specific
  order. A normal redraw keeps the saved shade.
- **Nothing leaves your PC.** Models load offline, the web UI answers only on
  `127.0.0.1`, and saves are only ever copied.

## How it fits together

```mermaid
flowchart LR
    save[("FM27 save")] -->|"copy"| snap["Snapshot copy"]
    snap -->|"sync process reads the copy"| players["Players<br/>(~22k at men's clubs)"]
    snap -->|"the save's league rules"| leagues["My league, the league<br/>above and below,<br/>continental cups"]
    players --> who{"Who will you<br/>actually look at?"}
    leagues -->|"top N% of each"| who
    who -->|"my club, league's top 2.5%,<br/>superstars"| A["Detailed (A)<br/>best of 3 + detail pass"]
    who -->|"youth, academy grads,<br/>league's top 12%, league above"| B["Standard (B)<br/>1 try"]
    who -->|"the rest of my league"| C["Light (C)<br/>1 try"]
    who -.->|"everyone else"| skip["No picture"]
    A --> queue[["Job queue"]]
    B --> queue
    C --> queue
    ui["Web UI<br/>hand picks"] --> queue
    queue --> gpu["GPU worker<br/>Animagine XL or RealVisXL (INT8)<br/>Z-Image-Turbo (NF4)"]
    gpu --> check{"Safe content, one person,<br/>head near the top?"}
    check -->|"pass"| pub["graphics/kitshot/<br/>+ config.xml"]
    check -.->|"fails 3 rounds"| review["Review page"]
    pub --> fm["FM27: Reload Skin"]
```

SQLite holds the roster, portrait history and job queue. The desktop app coordinates two
child processes through pipes.

- The **save watcher** starts a sync when a save changes. The **sync process** reads the
  snapshot, updates the roster and queues portraits. Its memory is released when it exits.
- The **GPU worker** draws and checks portraits. It can restart independently after a
  driver error and releases GPU memory when it stops.
- The **FastAPI dashboard** serves the queue, settings and manual requests while a sync runs.
  On native Windows, the Players page took a median of 132 ms at idle and 134 ms
  during a 55-second sync of a 326 MB save.

By default the worker waits while FM27 is running and frees the GPU when you start the
game. Its log is in `data/logs/kitshot.log`.

## The constraint

**One RTX 4080 (16 GB), shared with other programs.** Sixteen gigabytes sounds like
plenty, but Windows keeps about 3 GB of it, and FM27 and a browser need room too. The goal
is that a full Detailed (group A) job peaks **under 8 GiB** on every model. An opt-in GPU
test fails if the peak reaches 8.0 GiB.

## Design choices

### 1. Fitting in 8 GB: INT8, offloading and fp16 accumulation

First, a quick map. The anime model and the first photo model, Animagine XL 4.0 and
RealVisXL V5.0, are both from the Stable Diffusion XL family and share one code path, so
everything in this section applies to both and they peak at the same memory. The model
starts from noise and cleans it up in 28 steps (30 for RealVisXL). The part that does the cleaning is the
**UNet**, and it runs at every step. Around it sit some **helpers**: two text encoders that read the prompt,
a tagger that checks the finished picture, and an image encoder for reference faces. Each
helper works for about a second per job and sits idle the rest of the time.

The setup uses three tricks, each simple on its own.

**Trick 1: store the weights as INT8 and unpack one layer at a time.** The UNet has 700
large matrix layers in its transformer blocks. Each one is stored as INT8 (1 byte per
number instead of 2), with one scale factor per row, so rows with small and large values
both keep their detail. Right before a layer runs, only that layer is unpacked back to
fp16. The layer does its math and the fp16 copy is thrown away. It works like
vacuum-packed clothes: you unpack one outfit when you need it, and the suitcase stays
small.

This takes the UNet weights from **4.78 to 2.75 GiB**. The math itself is still ordinary
fp16, so there are no special kernels and no warm-up.

```mermaid
flowchart LR
    w["Layer weights in INT8<br/>+ one scale per row<br/>(stay on the GPU)"] -->|"unpack only this layer"| t["fp16 copy<br/>(freed right after)"]
    t --> mm(("matmul<br/>fp16 accumulation"))
    x["Input from the<br/>previous layer"] --> mm
    mm --> y["Output to the<br/>next layer"]
```

**Trick 2: keep the helpers in system RAM.** The text encoders (1.5 GiB), the tagger and
the face encoder wait in normal memory and move onto the GPU only for the moment they're
needed. Each trip takes time: 0.7 s for the text encoders, 0.2 s for the tagger. So the
text encoders don't make a trip per job. The worker encodes the prompts of the next 32
jobs in one trip and keeps the results (a few MB) in RAM. The model gets exactly the same
numbers as before, so the pictures don't change. What's left is the tagger's two trips, about 0.45 s per job.

**Trick 3: fp16 accumulation.** A matrix multiply adds up a lot of products. By default,
PyTorch adds them up in fp32, and on GeForce cards that runs the fp16 tensor cores at half
speed. One flag (`allow_fp16_accumulation`) makes the GPU add them up in fp16 instead. One
UNet step went from **184 to 145 ms**. The model's output changed by 0.04%, which is less
than switching the whole model to bf16 changes it. The flag is on only while the image
pipeline runs; the text encoders and the tagger keep fp32.

**The result, one step at a time:**

| Setup | One render | Group A player¹ | Peak VRAM² |
|---|---|---|---|
| Plain fp16 | 5.1 s | 19.9 s | 10.95 GiB |
| + fp16 accumulation | 4.1 s | 16.4 s | 10.95 GiB |
| + INT8 weights | 4.4 s | 17.2 s | 9.00 GiB |
| **+ helpers in system RAM (what runs today)** | **4.4 s** | **≈ 17.7 s** | **6.88 GiB** |

¹ Three candidate renders, a detail pass and the checks. The last row adds the ~0.45 s
per job that moving the helpers still costs (~1 s before prompts were encoded 32 jobs at
a time).<br>
² The memory PyTorch reserves at the peak of a whole group A job. fp16 accumulation
doesn't change memory, so the first two rows share one measurement. A re-draw with a
reference face goes from 11.82 to 7.70 GiB (−35%).

To be honest about it, **the big win is memory (−37%)**. Speed is a bonus. Renders are
14% faster, but moving the helpers takes back about 0.45 s per job, so a whole group A
player is about 11% faster. INT8 here is about memory, not speed: unpacking costs a little
time, and fp16 accumulation pays for it.

**The second photo model, Z-Image-Turbo, needs a different trick.** It is a 6-billion-parameter
transformer that draws in 9 steps, and even in INT8 its render alone peaked at 8.8 GiB. So the
layers in its transformer blocks are stored in 4-bit NF4 (one scale per 64 numbers) and
unpacked one layer at a time, as above. Its weights are published in fp32 (24.6 GB), so the
loader reads them tensor by tensor from the files straight onto the card instead of building the
whole model in system RAM first: RAM use while loading peaks at **4.3 GiB instead of
12.2 GiB**, which a 16 GB PC can spare. Its 4-billion-parameter text encoder waits in system
RAM in INT8, and the transformer steps off the card while prompts are encoded. A Detailed job
peaks at **6.2 GiB** and takes about 40 s. The render alone needs about 5.9 GiB in any preset,
so this model needs a card with 10 GB or more.

### 2. Why INT8, and not FP8, torch.compile or SageAttention

I tried every reasonable option on Animagine with the same 10 made-up players, the same
seeds and the same prompts, changing only the UNet's arithmetic. "Closeness" measures how near each
picture is to the plain fp16 picture (PSNR; higher means closer). bf16 serves as the
yardstick, because it's a precision change nobody would call harmful.

| Option | Speed-up (group A) | Closeness to fp16 | UNet weights | Start-up wait | Checks passed |
|---|---|---|---|---|---|
| Plain fp16 | 1.00× | (baseline) | 4.78 GiB | none | 20/20 |
| bf16 (the yardstick) | not timed | 24.9 dB | 4.78 GiB | none | 20/20 |
| fp16 accumulation | 1.24× | 30.9 dB | 4.78 GiB | none | 20/20 |
| + torch.compile | 1.26× | 31.7 dB | 4.78 GiB | 112 s | 20/20 |
| + SageAttention | 1.30× | 22.5 dB | 4.78 GiB | none | 20/20 |
| FP8 + torch.compile | 1.36× | 20.8 dB | 2.75 GiB | 192 s | 18/20 |
| INT8 weights and activations + torch.compile | 1.38× | 23.4 dB | 2.75 GiB | 184 s | 20/20 |
| **INT8 weights + fp16 accumulation (chosen)** | **1.16×** | **25.9 dB** | **2.75 GiB** | **none** | **20/20** |

The chosen setup is not the fastest. It won for four reasons.

**1. You can't see the difference.** Its pictures are closer to fp16 than bf16's are.
Here are two of the test players side by side:

| Plain fp16 | INT8 + fp16 accumulation |
|---|---|
| <img src="docs/images/fp16-910008.jpg" width="200" alt="Test player drawn in plain fp16"> | <img src="docs/images/int8-910008.jpg" width="200" alt="The same test player drawn with INT8 weights"> |
| <img src="docs/images/fp16-910010.jpg" width="200" alt="Second test player drawn in plain fp16"> | <img src="docs/images/int8-910010.jpg" width="200" alt="The second test player drawn with INT8 weights"> |

**2. The theory agrees.** INT8 with one scale per row keeps about 7 bits of precision,
while FP8 (E4M3) has 3 mantissa bits. On the 4080, INT8 math is at least as fast as FP8
(on paper they have the same peak), so FP8 would add error without adding speed. The test
showed exactly that: FP8 was as fast as INT8 with twice the error, and it lost one
player's hair colour.

**3. There's no warm-up.** The fastest rows need `torch.compile`, which takes about
3 minutes every time the worker starts. The worker restarts often, because it releases
the GPU whenever you open FM27. At about 3 s saved per player, it would have to draw more
than 60 group A players in one sitting before the wait paid off.

**4. There are no extra dependencies.** SageAttention is a little faster, but it adds a
package and moves the pictures further from fp16 than bf16 does.

### 3. Spend the GPU where you look: shares of your league

A save holds tens of thousands of players (21,834 at men's clubs in my test career), but
you mostly look at three kinds: **your own squad**, **the teams you play every week**, and
**the stars** who keep turning up in the news and in scouting. Those players get pictures,
the ones you see most often get the best pictures, and everyone else is skipped.

The catch is deciding who counts as good. A fixed cut such as "CA 120 or more" means a
squad player in the Premier League and a star in the sixth tier. With fixed numbers you
would retune them for every new career and again after every promotion, and they would
still be wrong in a league you never looked at. So the tool does not ask for numbers. It
reads the league structure from the save and takes **shares**: the top N% of each league's
candidates, the newgens and the players without a photo, ranked by CA or PA.

In one test career, Detailed's top 2.5% of National League North worked out to CA 80 or
PA 123. After promotion to the National League the same setting meant CA 93 or PA 128,
and nobody touched a number. In a League Two career it meant CA 102 or PA 135. Shares are
measured again at every sync, so they follow promotion and relegation by themselves.

| Group | Who (defaults) | Tries | Detail pass | Published size |
|---|---|---|---|---|
| **Detailed (A)** | Your first team and your staff; the top 2.5% of your league by CA or by PA; anyone with CA 165+ or PA 180+ | best of 3 | yes | 1024 px |
| **Standard (B)** | Your youth teams and the players you loaned out; your academy graduates after they leave; the top 12% of your league by CA or by PA; the top 15% of the league above by CA; the top 30% of a continental competition your club plays in; anyone with CA 145+ or PA 160+; journalists from your club's country and your press officers | 1 | no | 768 px |
| **Light (C)** | The top 60% of your league by CA, so most of the players you meet on match day have a face; the top 25% of the league above (the league below can be switched on too); the other clubs' managers in your league who have no photo | 1 | no | 512 px |
| none | Everyone else | no picture, unless you pick them by hand in the web UI | | |

A player takes the highest group any rule gives. Pictures are square by default, or 3:4
portraits; the published size is the height. With these defaults my test saves hold about
100–180 Detailed, 600–850 Standard and 650–800 Light people at any one time.

- **Where the leagues come from.** The save carries FM27's own competition rules, which
  list each nation's divisions from the top. The tool finds the division your first team
  plays in this season, the next level up and the next level down (parallel regional
  divisions such as National League North and South count as one level), and the
  Champions League, Europa League or Conference League when your club plays in the current
  edition. When the rules do not place your league, the league above and below switch
  themselves off and show as off in Settings instead of a guess; they come back once a
  later save places it.
- **Choose who gets a picture.** In Settings → Basic, pick your club only, your club
  and league, or everyone (default). Your club includes youth teams and players you
  loan out. The group counts update as you choose. Narrowing the scope cancels automatic
  requests outside it and keeps existing pictures, manual requests, group pins and your
  cutoff settings. When other clubs are included, you can also adjust reach. Settings
  → Advanced → Cutoffs shows each share with the CA or PA it works out to in your latest
  save ("≈ CA 84+") and a live count for each group. Manual mode turns your league's
  shares into fixed numbers, converted from the latest save so the same players stay
  picked.
- **Existing portraits.** Kitshot keeps built-in FM27 photos and external facepack portraits for
  players and staff at any club. A group A/B/C pin lets you replace one person's picture.
  “Ignore existing photos at my club” lets you replace photos for your own squad and staff.
  Never draw takes Kitshot's published picture out of FM27 and keeps its master in history.
- **Players without photos.** Real players with no photo from either source qualify by the
  same ability thresholds as newgens. Kitshot checks for facepack changes at startup and in
  the background, even when FM27 has not saved.
- **Queue order.** Hand-picked requests lead, then Detailed at your club by newest arrival,
  the rest of Detailed, Standard and Light by PA. Skipped work waits behind unskipped jobs.
  Within an equal priority, the worker groups jobs by model to reuse the one it has loaded.
- **Cost:** a Detailed player takes about 18 s on Animagine or RealVisXL and about 40 s on
  Z-Image-Turbo. A Standard or Light player takes a single render (~4.4 s on Animagine)
  plus the check.
- **Why Standard and Light still render at full size:** image models draw *worse*, not just smaller,
  below their native size. So every group renders at full size. The groups differ in how
  many tries they get, whether they get the detail pass, and how big the published file
  is.
- **Smaller graphics cards:** Settings → "Auto-configure for my GPU" asks the card and
  proposes picture settings for it: below 10 GB, best of 2 with no detail pass and the
  picture decoded in tiles; 10 and 11 GB, a smaller detail pass (1152×1472 instead of
  1344×1728). It lists each change first, saves them as one change that one Undo reverts,
  and never touches who gets a picture. On the RTX 4080 a Detailed job on Animagine or
  RealVisXL peaks at about 6.9 GiB of PyTorch memory with the defaults, 5.8 GiB with the
  10–11 GB preset and 4.5 GiB with the under-10 GB one (7.7, 6.7 and 5.0 GiB for a re-draw
  with a reference picture); Z-Image-Turbo stays near 6 GiB in every preset, so it is for
  10 GB cards and up. The presets are not yet tried on smaller cards.
- **Club kits from the game itself.** Kitshot reads FM27's own database in your install
  folder: each club's home shirt template and colours, and the goalkeeper's shirt. That is
  64,953 clubs, every club in the Premier League, LaLiga, Serie A and Bundesliga included.
  Thirty of the game's shirt templates become words: stripes, hoops, sleeves, halves, a sash,
  a chest band, a cross and so on, so Juventus gets its stripes and Parma its cross. The read
  is cached and repeated only after a game update; nothing of the game ships with Kitshot.
  [Reader](src/kitshot/datasource/game_kits.py) A hand-tuned kit table still comes first;
  colour estimates from FM27's shirt images cover what the database does not, and the rest
  get a neutral kit. Players finds pictures drawn with older kit info, to draw them again.
- **A new photo shoot each time.** The character sheet keeps a player's face, hair and
  eyes; each picture draws the rest. The kit is worn with short, long or layered sleeves,
  a collar, or as club training wear: a track jacket, open over the shirt or zipped to a
  high collar. The in-game date sets the season, so winter brings more long sleeves and
  jackets. Each player has a favourite style, and seniors now and then wear an armband.
  Poses combine arms and an angle (front, a turn, a head tilt, contrapposto), and the
  backdrop is a plain colour, a gradient or two tones, never the kit's or hair's colour.
- **Your staff too.** Coaches, physios, scouts, the board and your own manager get Detailed
  pictures, dressed for the job: suits and overcoats for the board, a suit or a bench coat
  for the manager, training wear and a whistle for coaches, lab coats for doctors, with the
  club's colours on a tie, scarf or jacket. Their ages are spread over the age looks from
  28 to 64, five years to a look, and Settings can move that span.
- **The people around the club.** Journalists and press officers get one picture each, in
  work clothes with a press pass or a lanyard. The other clubs' managers in your league
  get one too if FM27 has no photo of them. Pin someone you see often to Detailed and they
  are kept up to date like your own staff. On upgrade, Kitshot fixes journalist and press
  officer portraits published under an ID one below the in-game ID. The next publish updates
  the PNG filename and both `config.xml` mappings using the existing picture.
- **Settings are live.** Each setting is saved as you change it in the web UI, the page
  says who moved and what was queued, and Undo puts it back, several steps at once if you
  like. Shares are measured again at every sync. Newly eligible players join the queue,
  and existing pictures are never deleted.

### 4. Faces that grow up

A player who changes club or gets older should still look like themselves. Three things
make that work:

1. **A character sheet for each player:** hair colour and style, fringe, eye colour and
   shape, skin, accessory, mark and default expression. All randomness is seeded from the
   career, the player's ID and a version number, so the same inputs always give the same
   sheet and the same prompt. A fun extra: personality nudges the expression. High
   *Pressure* leans confident, and high *Professionalism* leans serious. Drawn as a man,
   a player also gets a look from his nation's region (228 nations mapped), facial hair
   that suits his age, and the age at which his hair starts to grey.
2. **Age wording:** the player's real age picks one of ten age descriptions for the
   prompt. When a tracked player's age moves into the next band, they're re-drawn.
3. **The old face as a reference:** when a player at your club is re-drawn, the tool crops
   the face from their current picture and gives it to **IP-Adapter plus-face** at a
   gentle strength of 0.1. I tested strengths from 0.1 to 0.8. From 0.4 up, kit accuracy
   dropped by 5–10 points, and an adapter that looked at the whole picture carried the old
   club's shirt into 30% of the new pictures. 0.1–0.2 gave the closest faces with no loss
   in kit accuracy. The reference stays gentle because any reference holds back the aging
   a little. It is taken only from a picture of the same model and gender, and
   Z-Image-Turbo, which has no IP-Adapter, re-draws from the sheet alone.

| Age 22 | Age 27 | Age 31 |
|---|---|---|
| <img src="docs/images/age-22.jpg" width="170" alt="Test character at age 22"> | <img src="docs/images/age-27.jpg" width="170" alt="The same character at age 27"> | <img src="docs/images/age-31.jpg" width="170" alt="The same character at age 31"> |

<sub>One test character drawn at three ages, each from the same sheet with her original
picture as the reference.</sub>

## Numbers

GPU timings were measured under WSL2 on the RTX 4080 while Windows shared the card.
Its speed drifted by up to 40% within minutes, so render-speed comparisons alternated the
baseline and variant runs and used the median.

| What | Result |
|---|---|
| Loading the model from disk | 6–10 s for Animagine or RealVisXL (incl. INT8 conversion); 13–20 s for Z-Image-Turbo (incl. NF4) |
| One render, 896×1152 | 4.4 s (Animagine, 28 steps); ~9.5 s (Z-Image-Turbo, 9 steps) |
| Detail pass, 1344×1728 | 4.0 s (Animagine); 10 s (Z-Image-Turbo) |
| Content and quality check | 0.03 s per picture |
| One Detailed player (3 renders + detail pass + checks) | ~18 s on Animagine, ~21 s on RealVisXL, ~40 s on Z-Image-Turbo |
| Peak VRAM for a Detailed job | 6.9 GiB on Animagine or RealVisXL (7.7 GiB with a reference face); 6.2 GiB on Z-Image-Turbo |
| GPU memory held between jobs | ~3.8 GiB; all freed after 5 idle minutes or when FM27 starts |
| First real squad run (Colchester, 52 players) | 154 of 156 candidates passed; all 52 players passed in the first round (19 min, before the speed-ups) |
| Reading and sorting a save | ~10 s for a 59 MB save, 55 s for a 320 MB save |
| Reading the league structure from the save's rules | 0.3 s on a 120 MB section, 0.7 s on 462 MB |
| Web UI players list, 33,000-player database | 5–40 ms per page |

The SQLite benchmark used a copy of a career with 181,315 people and added 40,000 synthetic
jobs to exercise queue and review filters. Timings are medians of seven warm runs. The
query rewrite returned identical results across 446 filter, sort and page combinations.
[SQLite benchmark](scripts/spikes/sqlite_indexes.py)

## Development

See the [project guide](AGENTS.md) for source setup, the repository layout and development
commands. From a prepared checkout, `uv run kitshot sync --dry-run` previews who would get a
portrait and `uv run kitshot status` shows careers and queued work.

### Tests

The default suite runs offline on synthetic data. It covers unit and integration
behaviour and checks parity between the Python and Rust image paths when both are
installed. [Test suite guide](tests/AGENTS.md)

```bash
env -u KITSHOT_TEST_GPU -u KITSHOT_TEST_SAVE HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  uv run --no-sync pytest -ra
```

With cached models, the opt-in GPU tests also check rendering, reference faces, encoding
equivalence and the 8 GiB budget: one file per image model (`test_gpu.py` for Animagine,
`test_gpu_realvis.py`, `test_gpu_zimage.py`), and `test_gpu_jobs.py` for whole jobs with
every model and gender. Run one file at a time.

```bash
KITSHOT_TEST_GPU=1 uv run --no-sync pytest tests/opt_in/test_gpu.py
```

### Release and source layout

The Windows release workflow runs the tests, builds the installer with Inno Setup and
publishes the executable with a SHA-256 checksum. [Release workflow](.github/workflows/release.yml)

| Path | Contents |
|---|---|
| [src/kitshot/](src/kitshot/) | Python pipeline, GPU renderer, FastAPI dashboard and desktop app |
| [native/](native/) | Rust image processing exposed to Python through PyO3 |
| [config/](config/) | Default settings and club kit colour overrides |
| [scripts/spikes/](scripts/spikes/) | Experiments behind the GPU and SQLite measurements |
| [tests/](tests/) | Unit, integration, parity and opt-in tests |
| [installer/](installer/) | Windows installer and payload staging |

## Known Limits

- **Platform coverage.** Tested on one RTX 4080 PC with the Steam edition of FM27, under
  native Windows and WSL2. Other GPUs, the experimental Radeon setup, fresh installs on other
  PCs, and the Epic and Game Pass editions are unverified.
- **Save compatibility.** Game patches can change the save format. The dashboard identifies
  unreadable builds and keeps existing portraits. The reader is pinned to
  [fmsave 0.14.9](https://pypi.org/project/fmsave/0.14.9/).
- **Portrait fidelity.** Kits approximate club colours and patterns: 27 of the game's 57
  shirt templates are drawn as colours without a layout, shorts are left to the model, and
  kits edited in a save are not read. A reference face helps preserve a player’s identity
  across redraws, and supported FM27 saves supply hair colour and skin tone, though other
  3D facial features are not read from the save. The photo models use sentence prompts and
  Animagine uses tags. All models apply the content and subject checks. Hair and eye colour
  help rank passing portraits.
- **Coverage and validation.** League levels were checked on English, Spanish, Italian and
  German pyramids, and careers only in England's fourth to sixth tiers. No test career has
  played in Europe yet, so the continental rule is tested on made-up fixtures only.
  Automatic save watching and age or transfer redraws still await final in-game verification.

## Install on Windows

Download and run `Kitshot-setup-<version>.exe` from the [latest Windows release](https://github.com/junepaykim/kitshot/releases/latest).

You’ll need 64-bit Windows 10 or 11, FM27, and a GPU with about 8 GB of VRAM (10 GB for
Z-Image-Turbo). Allow about 20 GB of free disk space for the default install or 40 GB for
an install that uses Z-Image-Turbo alone. Kitshot uses NVIDIA by default and offers
experimental support for the Radeon cards below. On NVIDIA, first launch sets up
Python and PyTorch (~3 GB). Kitshot then asks once before downloading the missing files for
all configured roles. From an empty cache, RealVisXL (the default) or Animagine alone takes
about 11.6 GB and Z-Image-Turbo alone takes 34.1 GB. All three together take about 51.4 GB,
with shared files counted once. The Dashboard shows the remaining size and free space in the
chosen cache. After Kitshot publishes the first portraits, choose **Reload Skin** in FM27.

### Experimental: AMD Radeon on Windows

**Experimental — unverified on Radeon hardware.** Install a current AMD Adrenalin driver
and check your card and Windows version against [AMD’s compatibility list](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/compatibility/compatibilityrad/windows/windows_compatibility.html).

| Radeon RX series | Target |
| --- | --- |
| 9070 | `gfx1201` |
| 9060 | `gfx1200` |
| 7900 | `gfx1100` |
| 7800 / 7700 | `gfx1101` |
| 7600 | `gfx1102` |

On first setup, `Start.bat` offers to set up experimental AMD support if Windows reports a
Radeon from the list above and detects no NVIDIA GPU. The prompt names the detected card
and shows the approximate download size (1.7 GB). Choose **Yes** to use the detected series
or **No** to continue with the default NVIDIA setup. If Windows lists your Radeon as
Microsoft Basic Display Adapter, install the AMD graphics driver first.

To choose a setup manually, quit Kitshot from the tray and open Command Prompt in the
Kitshot folder. Run `Start.bat --amd` and select your series, or run `Start.bat --nvidia`
to use NVIDIA. Later starts, repairs and updates reuse a saved choice. Extra files from
the other setup stay in `.venv` after a switch.

Try the default RealVisXL photo model first. When reporting success or failure, include your
GPU, Adrenalin driver version, the ROCm and torch versions on the hardware page, and the model.

### Updates

The dashboard checks daily. **Update now** installs a new version and keeps your portraits,
database and settings. You can turn off daily checks in **Settings → Advanced → System**.
Versions before the rename kept FM27's pictures in `graphics\facegen`; after the update, the
next sync or new picture moves them to `graphics\kitshot`. Then choose **Reload Skin** in FM27.

### Uninstall

Remove **Kitshot** from **Windows Settings → Apps** (still listed as **facegen** if it was
installed before the rename and only updated in the app). The program and its Python
environment always go; one window then lists, with sizes, what else to delete: Kitshot's
pictures in FM27, its pictures, database and settings, its downloaded models (other programs'
models in the Hugging Face cache stay) and uv's download cache. Settings → Advanced → System
lists the model files and the roles that use them. It can remove unused repositories or
clear unfinished downloads.

A copy only updated in the app keeps its older uninstaller until the newest installer has run
once; that one leaves the models in `%USERPROFILE%\.cache\huggingface\hub` (Kitshot's are the
`models--…` folders of RealVisXL, Z-Image-Turbo, Animagine, IP-Adapter and the WD EVA02
tagger) and uv's cache in `%LOCALAPPDATA%\uv\cache`.

---

The code is under the [MIT License](LICENSE).

<sub>Not affiliated with Sports Interactive or SEGA. Model weights are not included, and
each model has its own licence.</sub>
