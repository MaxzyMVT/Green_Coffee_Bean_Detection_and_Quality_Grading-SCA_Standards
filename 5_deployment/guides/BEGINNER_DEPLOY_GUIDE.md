# Coffee Bean Grading — Step-by-Step Setup Guide (no AI background needed)

This guide is for someone who has **never used Python or AI tools before**
and just wants to run the coffee bean grading tool on their own laptop, using
one file you were sent: `coffee-bean-grading-local.zip`. You'll get a small
website running on your own laptop that you open in your normal web
browser — no typing commands to grade a photo, just drag-and-drop.

No internet access is needed to use it day-to-day (only for the one-time
setup in Step 3).

If you get stuck on any step, re-read it slowly and check the
"If something goes wrong" section at the bottom before asking for help —
most problems are covered there.

## What you're doing, in plain terms

You'll install a free program called Python, unzip the file you were given,
double-click two setup files (once each), then double-click one more file
every time you want to use the tool. That opens a small local website in
your browser where you drag in a photo of coffee beans and it tells you how
many are good and how many are bad.

## What you need before starting

1. **A laptop** — Windows or Mac. (Linux works too, using the `.sh` files
   instead of the `.bat` ones mentioned below.)
2. **Internet connection** — only for the one-time install in Steps 1 and 3.
3. **The file `coffee-bean-grading-local.zip`** — given to you separately.
   It already contains everything needed (the website, both AI models, the
   setup scripts). You don't need anything else.

## Step 1 — Install Python

Python is the free program everything else runs inside.

**Windows:**
1. Go to https://www.python.org/downloads/ in your browser.
2. Click the big yellow "Download Python" button.
3. Open the downloaded file to start installing.
4. **Important:** on the very first install screen, tick the box that says
   **"Add python.exe to PATH"** (bottom of the window) before clicking
   Install. If you miss this box, the later steps will not work and you'll
   need to reinstall.
5. Click "Install Now" and wait for it to finish, then close the installer.

**Mac:**
1. Go to https://www.python.org/downloads/ in your browser.
2. Download the macOS installer and open it.
3. Click through Continue → Continue → Agree → Install (your Mac password
   will be asked for near the end — that's normal).

## Step 2 — Unzip the file

1. Find `coffee-bean-grading-local.zip` (probably in your Downloads folder).
2. **Windows:** right-click it → "Extract All..." → Extract. This creates a
   new folder with the same name.
   **Mac:** double-click it — it unzips itself into a new folder next to it.
3. Open that new folder. You should see files named `1_install`,
   `2_start`, an `artifacts` folder, and a `src` folder.
   If you don't see these, you unzipped the wrong file, or unzipped it
   somewhere you can't find — try again.

> **Windows only — if double-clicking anything below shows a blue
> "Windows protected your PC" screen:** click "More info", then "Run
> anyway". This happens because the file arrived from the internet
> (email/download), not because anything is wrong with it.

## Step 3 — One-time install

In the unzipped folder:

- **Windows:** double-click `1_install.bat`.
- **Mac:** double-click `1_install.sh`. (If Mac refuses to open it, right
  -click it → Open, then confirm "Open" in the popup that appears.)

A black/terminal window opens and starts downloading and installing things —
this takes a few minutes, and is completely normal to look like a wall of
text scrolling by. **Don't close the window** until it prints `Done.` near
the bottom, then you can close it.

This step installs a "CPU-only" version by default, which works on every
laptop, including ones without a dedicated graphics card. It'll be a little
slower per photo (a few seconds instead of under a second) than a
gaming-laptop setup would be — that's fine for normal use. If you know your
laptop has an NVIDIA graphics card and want it faster, mention that to
whoever gave you this guide — there's a faster variant of this step for that
case.

## Step 4 — Start the website

Every time you want to use the tool (not just the first time):

- **Windows:** double-click `2_start.bat`.
- **Mac:** double-click `2_start.sh`.

A terminal window opens. Wait until you see a line that says
**"Application startup complete."** — that means it's ready. **Keep this
window open** the whole time you're using the tool; closing it shuts the
website down. (Minimizing it is fine.)

In that same window, look for a line like:

```
Access key (share with anyone who should be able to run predictions): AbCdEf123...
```

**Copy that key** (the long jumble of letters/numbers after the colon) —
you'll paste it into the website in a moment.

## Step 5 — Open the website and grade a photo

1. Open your normal web browser (Chrome, Edge, Safari, whatever you use).
2. Go to this address: **http://127.0.0.1:8000**
3. Near the top, find the **"Access key"** box and paste the key you copied
   in Step 4, then save/confirm it (the page remembers it after that, you
   won't need to paste it again on this laptop).
4. Drag a coffee bean photo onto the big dashed box (or click it to choose a
   file from your computer). You can also drag in a **`.zip` of many
   photos** at once to grade them all in one go.
5. Wait a few seconds — the page shows the photo with a green box around
   every good bean and a red box around every bad bean, plus the total
   counts and percentage good.

To grade another photo, just drop a new one in — no need to restart
anything.

## When you're done

Close the browser tab, then close the terminal window from Step 4 (or press
`Ctrl+C` inside it first, then close it). Nothing keeps running in the
background after that. Next time, just repeat Step 4 (and Step 5) — Steps
1–3 are one-time only.

## If something goes wrong

- **Windows shows "Windows protected your PC" when opening a file** — click
  "More info" → "Run anyway". See the note under Step 2.
- **Double-clicking `1_install`/`2_start` does nothing, or flashes a window
  that instantly closes** — Python likely isn't installed correctly, or
  (Windows) the "Add python.exe to PATH" box was missed in Step 1.
  Reinstall Python and make sure that box is ticked.
- **Mac says the file "cannot be opened because it is from an unidentified
  developer"** — right-click the file → Open, then click "Open" in the
  dialog that appears (only needs doing once per file).
- **Step 3 seems stuck / very slow** — this is usually just a slow download,
  not actually stuck. Leave it for a few minutes. If it's been over 10
  minutes with no change at all, close the window and run `1_install`
  again.
- **The browser says "This site can't be reached" at
  http://127.0.0.1:8000** — the Step 4 terminal window either isn't open,
  hasn't finished starting yet (wait for "Application startup complete"),
  or was closed. Reopen it with `2_start` and wait.
- **The website says "Backend unreachable"** at the top — same cause as
  above: the Step 4 terminal window needs to be open and fully started.
- **"Missing or invalid access key"** when grading a photo — copy the key
  again from the Step 4 terminal window (it's printed fresh every time you
  start it) and re-paste it into the Access key box on the website.
- **A `.heic` photo (common on iPhones) fails to load** — this should work
  out of the box; if it doesn't, mention it to whoever gave you this guide.
- **"0 beans" detected on a photo that clearly has beans in it** — the photo
  needs to be taken from directly above (not at an angle), with beans spread
  out (not piled up) on a plain background, in reasonably even light.
- **Still stuck** — go back to whoever gave you the zip file with the exact
  error message shown in the terminal window (copy-paste the text, don't
  paraphrase it) or a screenshot.

## A note on trusting the results

This tool gives its best estimate per bean, not a certified inspection —
treat the good/bad counts as a fast first pass, not a final answer for
anything that requires formal certification. It performs noticeably better
on clear, well-lit, top-down photos than on rushed or dim ones.
