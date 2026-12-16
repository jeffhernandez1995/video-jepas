"""Mac-side controller of the tier-1 arms on NOTS (2026-12-03). Stateless and safe to stop and restart: every pass
re-reads NOTS (squeue + the run directories) and Tamara, and only state that cannot be re-derived (job ids,
attempts) lives in STATE. A failed ssh (VPN down, name resolution) skips the rest of the pass.
Each pass:
  1. submit the next arms (tier1_arms.py order) while fewer than CAP tier-1 jobs are queued or running; an arm
     whose job ended before the rung's milestone (checkpoint_epoch<STOP>.pt) is resubmitted (it resumes from checkpoint_last.pt) up to
     MAX_ATTEMPTS times, unless its log shows a Python traceback (then it is flagged and left alone);
  2. move every new milestone (e015, e030, e045, e060) to Tamara through the Mac: NOTS -> STAGE -> Tamara
     runs/<run>/, md5 checked at both ends; the .md5 file on Tamara is written last and marks the hand-off
     (Tamara's tier1_probes.sh then runs the wide-grid fast probes); config.json and calibration go along;
  3. write STATUS (one row per arm: site, job ids, state, epoch reached, milestones on Tamara, probes done).
Every pass also writes ~/xfer/tier1/nots_running ("<running tier-1 NOTS jobs> <unix time>"), read by Tamara's
v3_checks.sh (the v3 checks use GPUs 6-7 only while NOTS runs no arm).
  python3 tier1_ctl.py [--once]
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tier1_arms  # noqa: E402

NOTS, TAMARA, FUWEN = 'NOTS_HOST', 'TAMARA_HOST', 'FUWEN_HOST'
CLAIMS = '~/xfer/tier1/claims'          # shared home of Tamara and Fuwen: which site started an arm
BASE = Path.home() / 'tier1'
STATE, STATUS, STAGE = BASE / 'state.json', BASE / 'status.tsv', BASE / 'stage'
NR, TR = '/scratch/CLUSTER_USER/runs_tier1', '/scratch/CLUSTER_USER/runs'
SBATCH = '/home/CLUSTER_USER/snapshots/tier1_run/tier1_nots.sbatch'   # 12-04: calibration not compiled (code: snapshots/tier1)
OTHER = ('fuwen', 'tamara')              # claims of the other sites
CAP, MAX_ATTEMPTS, MILESTONES = 2, 4, (15, 30, 45, 60)   # 2 since 12-04 (t1b1 moved to Tamara; no new NOTS arms until decided)
STOP = 30                               # the rung (user 2026-12-04 "Yes, epoch 30 first"; was 60)
# jobs submitted before the rung change run the old sbatch (--stop-epoch 60, stored by Slurm): they are stopped
# with stop_requested (checked every 50 steps) right after their e030 milestone, by a watcher started near e030
OLD_JOBS = {'3060100', '3060102', '3060103'}
WATCH = {}                              # run -> Popen of its e030 stop watcher
SSH = ['ssh', '-o', 'ConnectTimeout=30', '-o', 'ServerAliveInterval=30', '-o', 'BatchMode=yes']


def sh(host, cmd, timeout=300):
    r = subprocess.run(SSH + [host, cmd], capture_output=True, text=True, timeout=timeout)
    if r.returncode not in (0, 1) or 'Could not resolve' in r.stderr:
        raise RuntimeError(f'{host}: rc {r.returncode}: {r.stderr.strip()[:200]}')
    return '\n'.join(l for l in r.stdout.splitlines() if not l.startswith('**'))


def log(msg):
    print(time.strftime('%F %T'), msg, flush=True)


def hours(arm):
    return '05:00:00' if arm['gamma'] is not None else '09:00:00' if arm['cost'] > 1.5 else '06:00:00'


def one_pass(arms, st):
    q = sh(NOTS, 'squeue -u CLUSTER_USER -h -o "%i|%j|%T"')
    active = {}
    for line in q.splitlines():
        jid, name, state = line.split('|')
        if name.startswith('t1:'):
            active[name[3:]] = (jid, state)
    names = ' '.join(a['name'] for a in arms)
    running = sum(1 for _, (_, state) in active.items() if state == 'RUNNING')
    sh(TAMARA, f'echo "{running} $(date +%s)" > ~/xfer/tier1/nots_running.tmp && mv ~/xfer/tier1/nots_running.tmp ~/xfer/tier1/nots_running')
    listing = sh(NOTS, f'cd {NR} 2>/dev/null && for r in {names}; do [ -d $r ] && echo "$r $(ls $r | tr "\\n" " ")"; done')
    files = {l.split()[0]: set(l.split()[1:]) for l in listing.splitlines() if l.strip()}
    cl = sh(TAMARA, f'mkdir -p {CLAIMS} && cd {CLAIMS} && for f in *; do [ -f "$f" ] && echo "$f $(head -1 $f)"; done')
    claims = {l.split()[0]: ' '.join(l.split()[1:]) for l in cl.splitlines() if l.strip()}
    tw = sh(TAMARA, f'cd {NR} 2>/dev/null && for r in {names}; do [ -d $r ] && echo "$r $(ls $r | tr "\\n" " ")"; done')
    twfiles = {l.split()[0]: set(l.split()[1:]) for l in tw.splitlines() if l.strip()}
    fl = sh(FUWEN, f'cd {NR} 2>/dev/null && for r in {names}; do [ -d $r ] && echo "$r $(ls $r | tr "\n" " ")"; done; '
                   f'tmux has-session -t tier1 2>/dev/null && echo "@tmux running"')
    ffiles = {l.split()[0]: set(l.split()[1:]) for l in fl.splitlines() if l.strip() and not l.startswith('@')}
    # 0. hand-overs (user 12-04 "Yes, whoever is first"): a site runner asks for an arm still queued on NOTS with
    #    claims/<run>.want; the job is cancelled only while PENDING, its absence checked with squeue, then the
    #    claim is the site's; a job that has started keeps the arm (<run>.denied)
    for name, val in list(claims.items()):
        if not name.endswith('.want'):
            continue
        r, site = name[:-5], val.split()[0]
        if r in active and active[r][1] == 'PENDING':
            jid = active[r][0]
            sh(NOTS, f'scancel --state=PENDING {jid}'); time.sleep(10)   # never a job that has just started
            if sh(NOTS, f'squeue -h -j {jid} -o %T 2>/dev/null').strip():
                log(f'{r}: job {jid} cancelled but still listed; hand-over retried next pass'); continue
            sh(TAMARA, f'cd {CLAIMS} && echo "{site} $(date +%F_%T) (handed over from NOTS job {jid}, cancelled while pending)" '
                       f'> {r}.tmp && mv {r}.tmp {r} && rm -f {r}.want')
            del active[r]
            claims[r] = site
            log(f'{r}: NOTS job {jid} cancelled while pending (gone from squeue); handed over to {site}')
        elif r in active:
            sh(TAMARA, f'cd {CLAIMS} && echo "nots {active[r][0]} {active[r][1]} $(date +%F_%T)" > {r}.denied')
            log(f'{r}: {site} asked, NOTS job {active[r][0]} is {active[r][1]}: kept by NOTS')
    # 1. submissions (12-04: no new arm goes to NOTS; only resubmissions of arms NOTS already has)
    for a in arms:
        r, f = a['name'], files.get(a['name'], set())
        rec = st.setdefault(r, dict(jobs=[], flagged=None))
        done = (f'stopped_epoch{STOP:03d}.json' in f or 'training_finished.json' in f
                or (f'checkpoint_epoch{STOP:03d}.pt' in f and r not in active))
        if done or r in active or rec['flagged'] or claims.get(r, '').startswith(OTHER) or 'FAILED' in claims.get(r, ''):
            continue
        if rec['jobs']:                                   # an earlier attempt ended: why?
            last = rec['jobs'][-1]
            tb = sh(NOTS, f'grep -l "Traceback" {NR}/{r}/train.log {NR}/{r}/calibration.log 2>/dev/null; '
                          f'grep -c "Traceback" /scratch/CLUSTER_USER/logs/t1:{r}_{last}.out 2>/dev/null')
            if 'log' in tb or tb.strip().endswith(tuple('123456789')):
                rec['flagged'] = f'traceback after job {last}'
                log(f'{r}: flagged ({rec["flagged"]})')
                continue
            if len(rec['jobs']) >= MAX_ATTEMPTS:
                rec['flagged'] = f'{len(rec["jobs"])} attempts'
                continue
        if not rec['jobs'] or sum(1 for n in active if n in {x['name'] for x in arms}) >= CAP:
            continue
        # atomic claim (noclobber) before submitting: Tamara and Fuwen may have claimed the arm since this pass began
        # (a "hold ..." claim is taken with an atomic rename, as the site runners do)
        ok = sh(TAMARA, f'cd {CLAIMS} && if ( set -C; echo "nots pending $(date +%F_%T)" > {r} ) 2>/dev/null '
                        f'|| {{ head -1 {r} | grep -q "^nots" && ! head -1 {r} | grep -q FAILED; }} '
                        f'|| {{ head -1 {r} | grep -q "^hold" && mv {r} {r}.taking.nots.$$ 2>/dev/null '
                        f'&& ( set -C; echo "nots pending $(date +%F_%T)" > {r} ) 2>/dev/null; rc=$?; rm -f {r}.taking.nots.$$; [ $rc = 0 ]; }}; '
                        f'then echo CLAIMED; else echo "TAKEN $(head -1 {r})"; fi')
        if not ok.strip().startswith('CLAIMED'):
            log(f'{r}: not submitted, {ok.strip()}'); continue
        env = (f'RUN={r} ARM={a["arm"]} SEED={a["seed"]} CAL={1 if a["calibrate"] else 0} '
               f'GAMMA={a["gamma"] if a["gamma"] is not None else ""} STOP={STOP} SETS="{" ".join(a["set"])}"')
        out = sh(NOTS, f'cd /home/CLUSTER_USER/snapshots/tier1 && {env} sbatch --export=ALL -J "t1:{r}" -t {hours(a)} {SBATCH}')
        jid = out.strip().split()[-1] if out.strip() else None
        if jid and jid.isdigit():
            sh(TAMARA, f'echo "nots {jid} $(date +%F_%T)" > {CLAIMS}/{r}')
            rec['jobs'].append(jid)
            active[r] = (jid, 'PENDING')
            log(f'{r}: submitted job {jid} ({hours(a)})')
    STATE.write_text(json.dumps(st, indent=1) + '\n')
    # 1b. stop the old-sbatch jobs at the rung
    for r, (jid, state) in active.items():
        if jid not in OLD_JOBS or state != 'RUNNING':
            continue
        d, ck = f'{NR}/{r}', f'checkpoint_epoch{STOP:03d}.pt'
        f = files.get(r, set())
        if ck in f:
            if 'stop_requested' not in f and not st[r].get('stop_touched'):
                sh(NOTS, f'touch {d}/stop_requested'); log(f'{r}: {ck} there, stop_requested touched (late)')
            st[r]['stop_touched'] = True
            continue
        if r in WATCH and WATCH[r].poll() is None:
            continue
        ep = sh(NOTS, f'tail -c 3000 {d}/train.log 2>/dev/null | grep -o \'"epoch": [0-9.]*\' | tail -1 | cut -d" " -f2').strip()
        if ep and float(ep) >= STOP - 1.5:
            WATCH[r] = subprocess.Popen(SSH + [NOTS, f'until [ -f {d}/{ck} ]; do sleep 10; done; touch {d}/stop_requested'],
                                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            log(f'{r}: epoch {ep}, e{STOP:03d} stop watcher started')
    STATE.write_text(json.dumps(st, indent=1) + '\n')
    # 2. hand-offs to Tamara
    tl = sh(TAMARA, f'cd {TR} && for r in {names}; do [ -d $r ] && echo "$r $(ls $r $r/evals_tier1 2>/dev/null | tr "\\n" " ")"; done')
    tfiles = {l.split()[0]: set(l.split()[1:]) for l in tl.splitlines() if l.strip()}
    for a in arms:
        r = a['name']
        for ep in MILESTONES:
            ck = f'checkpoint_epoch{ep:03d}.pt'
            if ck not in files.get(r, set()) or f'{ck}.md5' in tfiles.get(r, set()):
                continue
            stage = STAGE / r
            stage.mkdir(parents=True, exist_ok=True)
            src = sh(NOTS, f'cd {NR}/{r} && md5sum {ck} | cut -d" " -f1').strip()
            subprocess.run(['rsync', '-a', '-e', ' '.join(SSH), f'{NOTS}:{NR}/{r}/{ck}', f'{NOTS}:{NR}/{r}/config.json',
                            str(stage) + '/'], check=True, timeout=1800, capture_output=True)
            if (STAGE / r / 'calibration').exists() is False:
                subprocess.run(['rsync', '-a', '-e', ' '.join(SSH), f'{NOTS}:{NR}/{r}/calibration', str(stage) + '/'],
                               timeout=600, capture_output=True)
            local = subprocess.run(['md5', '-q', str(stage / ck)], capture_output=True, text=True).stdout.strip()
            if local != src:
                log(f'{r} {ck}: md5 mismatch NOTS -> Mac, retry next pass'); continue
            sh(TAMARA, f'mkdir -p {TR}/{r}')
            subprocess.run(['rsync', '-a', '-e', ' '.join(SSH), str(stage) + '/', f'{TAMARA}:{TR}/{r}/'],
                           check=True, timeout=1800, capture_output=True)
            dst = sh(TAMARA, f'cd {TR}/{r} && md5sum {ck} | cut -d" " -f1').strip()
            if dst != src:
                log(f'{r} {ck}: md5 mismatch Mac -> Tamara, retry next pass'); continue
            sh(TAMARA, f'cd {TR}/{r} && echo "{src}  {ck}" > {ck}.md5.tmp && mv {ck}.md5.tmp {ck}.md5')
            log(f'{r} {ck}: on Tamara (md5 {src[:8]})')
            tfiles.setdefault(r, set()).add(f'{ck}.md5')
    # 3. status
    rows = ['order\tarm\tsite\tjobs\tstate\tepoch_reached\ton_tamara\tprobes_done\tnote']
    for i, a in enumerate(arms, 1):
        r, tf, rec = a['name'], tfiles.get(a['name'], set()), st.get(a['name'], {})
        site = next((x for x in OTHER if claims.get(r, '').startswith(x)), None)
        f = ffiles.get(r, set()) if site == 'fuwen' else twfiles.get(r, set()) if site == 'tamara' else files.get(r, set())
        eps = [ep for ep in MILESTONES if f'checkpoint_epoch{ep:03d}.pt' in f]
        if site:
            state = (f'done_e{STOP:03d}' if f'checkpoint_epoch{STOP:03d}.pt' in f and 'stop_requested' not in f
                     else 'FAILED' if 'FAILED' in claims[r].split('(')[0]   # 12-05: ignore '(was FAILED ...)' history
                     else 'running/claimed')
        else:
            state = (f'done_e{STOP:03d}' if f'checkpoint_epoch{STOP:03d}.pt' in f and r not in active
                     else active[r][1] if r in active
                     else 'FAILED' if 'FAILED' in claims.get(r, '').split('(')[0] else 'flagged' if rec.get('flagged')
                     else 'held' if claims.get(r, '').startswith('hold') else 'ended' if rec.get('jobs') else 'not_submitted')
        on_t = [ep for ep in MILESTONES if f'checkpoint_epoch{ep:03d}.pt.md5' in tf]
        probes = [ep for ep in MILESTONES if f'e{ep:03d}_full_student_k400-ssv2.json' in tf]
        rows.append('\t'.join(map(str, [i, r, site.capitalize() if site else 'NOTS' if rec.get('jobs') else '-',
                                        ','.join(rec.get('jobs', [])) or '-', state,
                                        max(eps) if eps else 0, ','.join(map(str, on_t)) or '-',
                                        ','.join(map(str, probes)) or '-',
                                        claims.get(r, '') if site or not claims.get(r, '').startswith('nots')
                                        else rec.get('flagged') or ''])))
    STATUS.write_text('\n'.join(rows) + f'\n# run B [emamse_m90_h1248_sigreg_k710_vitt]: K400 whole-video probe on Fuwen '
                      f'deferred (not cancelled; checkpoint kept; Fuwen probe snapshot parked as wv2s.parked_runB_k400_deferred)'
                      f'\n# updated {time.strftime("%F %T")}\n')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--once', action='store_true')
    p.add_argument('--every', type=int, default=600)
    a = p.parse_args()
    BASE.mkdir(parents=True, exist_ok=True)
    arms = tier1_arms.all_arms(world=4)
    while True:
        st = json.loads(STATE.read_text()) if STATE.exists() else {}
        try:
            one_pass(arms, st)
        except Exception as e:  # noqa: BLE001  (network, VPN, a busy host: try again next pass)
            log(f'pass skipped: {e!r}'[:300])
        if a.once:
            break
        time.sleep(a.every)


if __name__ == '__main__':
    main()
