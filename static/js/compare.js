/* RobotDLSS demo viewer.
 *
 * Each demo is ONE video that holds several panels of the same frames on a grid (simulator input, RobotDLSS, other
 * cameras, other reference photos).  The <video> itself is never shown.  Every tile of the viewer is a <canvas> that
 * draws two panels of the current frame, one on each side of a draggable split line, by copying sub-rectangles of
 * the video (the panel boxes come from the media manifest, via the JSON that build.py puts inside each
 * <figure data-rd>).  All tiles and both sides come from the same decoded frame, so they can never drift apart.
 *
 *   variants  the clips of a viewer (the tabs).  A clip that ends hands over to the next one.
 *   states    several panel pairs inside one clip (e.g. other reference photos).  They take turns every `cycle`
 *             seconds without loading anything; a chip under the video selects one.
 *   segments  the cuts of a reel (hero): the caption follows them.
 *   wipe      the split line sweeps from the left panel to the right one at the start of every segment / state,
 *             until the reader takes the line.  (Not used on the page: split lines start in the middle.)
 *   hint      once, about 2 s after the viewer first plays, the split line swings out to both sides and comes back
 *             to the middle: it shows that the line can be dragged and that both sides stay pixel-aligned.
 *
 * Controls (play / pause, scrubber, reference photos) lie over the bottom of the picture and show on hover, on
 * keyboard focus and while the video is paused.
 *
 * Loading is lazy: poster image first; the video is fetched and played only while the viewer is on screen; at most a
 * few videos play (and stay loaded) at once.  With "prefers-reduced-motion" nothing plays until the reader asks.
 */
(() => {
  'use strict';

  const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
  const HAS_RVFC = 'requestVideoFrameCallback' in HTMLVideoElement.prototype;
  const MAX_LOADED = 4;                                             // videos that keep their data while off screen
  const HINT_WAIT = 2.0, HINT_LEN = 2.4;                           // the hint swing of the split line, in seconds
  const maxPlaying = () => (window.innerWidth < 760 ? 1 : 2);       // videos decoding at the same time
  const viewers = [];

  const ICON = {
    play: '<svg viewBox="0 0 16 16" width="16" height="16" aria-hidden="true"><path d="M4 2.5v11l9.5-5.5z" fill="currentColor"/></svg>',
    pause: '<svg viewBox="0 0 16 16" width="16" height="16" aria-hidden="true"><path d="M3.5 2.5h3v11h-3zM9.5 2.5h3v11h-3z" fill="currentColor"/></svg>',
    knob: '<svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true"><path d="M9 6l-6 6 6 6M15 6l6 6-6 6" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/></svg>',
    photos: '<svg viewBox="0 0 16 16" width="15" height="15" aria-hidden="true"><rect x="1.5" y="3" width="13" height="10" rx="2" fill="none" stroke="currentColor" stroke-width="1.4"/><circle cx="5.4" cy="6.6" r="1.2" fill="currentColor"/><path d="M2.5 12l3.6-3.4 2.4 2.2 2.4-2.6 2.8 3" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linejoin="round"/></svg>',
  };

  function el(tag, cls, props) {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (props) for (const k in props) {
      if (k === 'text') e.textContent = props[k];
      else if (k === 'html') e.innerHTML = props[k];
      else e.setAttribute(k, props[k]);
    }
    return e;
  }

  const kindOf = (key) => (/^(sim|mesh)/.test(key) ? 'sim' : /^(real|front|wrist|orig)/.test(key) ? 'other' : 'ours');
  const tidy = (s) => (s ? s.charAt(0).toUpperCase() + s.slice(1).replace(/\s*->\s*/g, ' → ') : '');
  const clock = (t) => { t = Math.max(0, Math.floor(t || 0)); return Math.floor(t / 60) + ':' + String(t % 60).padStart(2, '0'); };
  const ease = (x) => (x <= 0 ? 0 : x >= 1 ? 1 : x * x * (3 - 2 * x));

  /* Source rectangles for a left / right pair.  Panels of equal size are cut to the area where BOTH hold real
     pixels (a panel can be padded with black by a few pixels), which keeps the two sides pixel-aligned. */
  function pairRects(pa, pb) {
    const ca = pa.c;
    if (!pb) return [[pa.x + ca[0], pa.y + ca[1], ca[2], ca[3]], null];
    const cb = pb.c;
    if (pa.w !== pb.w || pa.h !== pb.h) {
      return [[pa.x + ca[0], pa.y + ca[1], ca[2], ca[3]], [pb.x + cb[0], pb.y + cb[1], cb[2], cb[3]]];
    }
    const x0 = Math.max(ca[0], cb[0]), y0 = Math.max(ca[1], cb[1]);
    const x1 = Math.min(ca[0] + ca[2], cb[0] + cb[2]), y1 = Math.min(ca[1] + ca[3], cb[1] + cb[3]);
    return [[pa.x + x0, pa.y + y0, x1 - x0, y1 - y0], [pb.x + x0, pb.y + y0, x1 - x0, y1 - y0]];
  }

  class Viewer {
    constructor(root) {
      this.root = root;
      this.data = JSON.parse(root.querySelector('script[type="application/json"]').textContent);
      this.frame = root.querySelector('.rd-frame');
      this.stage = root.querySelector('.rd-stage');
      this.refsBox = root.querySelector('.rd-refs');
      this.statesEl = root.querySelector('.rd-states');
      this.descEl = root.querySelector('.rd-desc');
      this.creditEl = root.querySelector('.rd-credit');
      this.tabs = Array.from(root.querySelectorAll('.rd-tab'));
      this.split = typeof this.data.split === 'number' ? this.data.split : 0.5;
      this.autoWipe = !!this.data.wipe && !reduceMotion.matches;
      this.hint = !!this.data.hint && !reduceMotion.matches;   // one swing of the split line, see hintTick()
      this.hintT = 0;                                          // seconds of playback since the viewer first played
      this.hintLast = null;
      this.cycle = Number(this.data.cycle) || 0;       // seconds per state; 0 = states change only by hand
      this.autoState = this.cycle > 0;
      this.si = 0;
      this.segi = -1;
      this.views = [];
      this.video = null;
      this.hasSrc = false;          // the <video> has a source assigned
      this.videoOK = false;         // ... and has decoded a frame of the CURRENT variant
      this.posterImg = null;
      this.near = false;            // within reach of the viewport: poster is loaded
      this.visible = false;
      this.userPaused = reduceMotion.matches;
      this.pinned = 0;
      this.lastVisible = 0;
      this.refsOpen = !!this.data.refsOpen;

      this.viewsEl = el('div', 'rd-views');
      this.stage.appendChild(this.viewsEl);
      this.buildControls();
      this.tabs.forEach((t) => t.addEventListener('click', () => this.setVariant(Number(t.dataset.i))));
      if ('ResizeObserver' in window) new ResizeObserver(() => this.layout()).observe(this.stage);
      else window.addEventListener('resize', () => this.layout());

      this.stage.classList.add('is-ready');
      this.setVariant(0);
      this.syncUI();
    }

    get variant() { return this.data.variants[this.vi]; }
    get state() { return this.variant.states[this.si]; }

    /* ------------------------------------------------------------------------------------------- structure */
    buildControls() {
      const ctl = el('div', 'rd-ctl');
      this.playBtn = el('button', 'rd-ic rd-play', { type: 'button' });
      this.playBtn.addEventListener('click', () => this.togglePlay());
      this.seek = el('div', 'rd-seek', { role: 'slider', tabindex: '0', 'aria-label': 'Position in the video', 'aria-valuemin': '0', 'aria-valuemax': '100' });
      this.seekFill = el('div', 'rd-seek-fill');
      this.seekTicks = el('div', 'rd-seek-ticks');
      const track = el('div', 'rd-seek-track');
      track.append(this.seekFill, this.seekTicks);
      this.seek.appendChild(track);
      this.timeEl = el('span', 'rd-time', { text: '0:00' });
      this.refsBtn = el('button', 'rd-ic rd-refsbtn', { type: 'button', 'aria-expanded': String(this.refsOpen), html: ICON.photos + '<span>References</span>' });
      this.refsBtn.addEventListener('click', () => {
        this.refsOpen = !this.refsOpen;
        this.refsBtn.setAttribute('aria-expanded', String(this.refsOpen));
        this.renderRefs();
      });
      ctl.append(this.playBtn, this.seek, this.timeEl, this.refsBtn);
      this.stage.appendChild(ctl);
      this.ctl = ctl;
      this.bigPlay = el('button', 'rd-bigplay', { type: 'button', 'aria-label': 'Play video', html: ICON.play });
      this.bigPlay.addEventListener('click', () => this.togglePlay());
      this.stage.appendChild(this.bigPlay);
      this.failNote = el('span', 'rd-fail', { role: 'status', text: 'The video could not be loaded; showing a still frame.', hidden: '' });
      this.stage.appendChild(this.failNote);

      const seekTo = (e) => {
        const r = this.seek.getBoundingClientRect();
        this.seekFrac(Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)));
      };
      let down = false;
      this.seek.addEventListener('pointerdown', (e) => {
        if (e.button > 0) return;
        down = true;
        try { this.seek.setPointerCapture(e.pointerId); } catch (_) { /* older browsers */ }
        seekTo(e);
        e.preventDefault();
      });
      this.seek.addEventListener('pointermove', (e) => { if (down) seekTo(e); });
      const up = () => { down = false; };
      this.seek.addEventListener('pointerup', up);
      this.seek.addEventListener('pointercancel', up);
      this.seek.addEventListener('keydown', (e) => {
        const d = this.duration();
        if (!d || !this.video) return;
        let t = this.video.currentTime;
        if (e.key === 'ArrowLeft') t -= 2; else if (e.key === 'ArrowRight') t += 2;
        else if (e.key === 'Home') t = 0; else if (e.key === 'End') t = d - 0.1; else return;
        e.preventDefault();
        this.seekFrac(Math.min(1, Math.max(0, t / d)));
      });
      // touch screens have no hover: a tap on the picture shows the controls for a few seconds
      this.stage.addEventListener('pointerup', (e) => {
        if (e.pointerType === 'mouse') return;
        this.frame.classList.add('is-touched');
        clearTimeout(this.touchTimer);
        this.touchTimer = setTimeout(() => this.frame.classList.remove('is-touched'), 3200);
      });
    }

    duration() {
      const v = this.variant;
      const d = this.video && isFinite(this.video.duration) && this.videoOK ? this.video.duration : 0;
      return d || v.frames / v.fps;
    }

    seekFrac(f) {
      const t = f * this.duration();
      if (this.hasSrc && this.videoOK) {
        try { this.video.currentTime = Math.min(t, Math.max(0, this.duration() - 0.05)); } catch (_) { /* not seekable yet */ }
      } else {
        this.resumeAt = t;
        this.pendingTime = t;
      }
      this.tick(t);
    }

    setVariant(i, auto) {
      const prev = this.vi === undefined ? null : this.variant;
      if (prev && i === this.vi) return;
      this.vi = i;
      const v = this.variant;
      this.tabs.forEach((t, k) => {
        t.setAttribute('aria-pressed', String(k === i));
        t.style.setProperty('--rd-p', '0');
      });
      if (!auto && this.tabs[i] && this.tabs[i].scrollIntoView && prev) {
        try { this.tabs[i].scrollIntoView({ block: 'nearest', inline: 'nearest' }); } catch (_) { /* old browsers */ }
      }
      this.si = 0;
      this.segi = -1;
      this.autoState = this.cycle > 0;
      this.posterImg = null;
      this.posterFor = null;
      this.buildStates();
      this.buildViews();
      this.buildTicks();
      this.descEl.textContent = v.desc;
      this.creditEl.hidden = !v.credit;
      this.creditEl.textContent = v.credit ? 'Source: ' + v.credit : '';
      this.renderRefs();
      if (this.hasSrc) {
        const wasPlaying = !this.video.paused || !!auto;
        this.videoOK = false;
        this.pendingTime = null;
        this.video.src = v.src;
        this.video.load();
        if (wasPlaying && !this.userPaused) this.play();
      } else {
        this.resumeAt = 0;
      }
      if (this.near) this.ensurePoster();
      this.tick(0);
      schedule();
    }

    setState(i, byHand) {
      if (byHand) this.autoState = false;
      if (i === this.si) { this.syncStates(); return; }
      this.si = i;
      this.buildViews();
      this.syncStates();
      this.renderRefs();
      this.draw();
    }

    buildStates() {
      const v = this.variant, box = this.statesEl;
      if (!box) return;
      box.textContent = '';
      box.hidden = v.states.length < 2;
      if (box.hidden) return;
      if (this.data.states_title) box.appendChild(el('span', 'rd-states-title', { text: this.data.states_title }));
      this.stateBtns = v.states.map((st, i) => {
        const b = el('button', 'rd-state', { type: 'button', 'aria-pressed': 'false' });
        (st.imgs || []).forEach((r) => b.appendChild(el('img', '', {
          src: v.refs.dir + r.f + '?v=' + v.refs.ver, width: r.w, height: r.h, alt: '', loading: 'lazy', decoding: 'async',
        })));
        b.appendChild(el('span', '', { text: st.label }));
        b.addEventListener('click', () => this.setState(i, true));
        box.appendChild(b);
        return b;
      });
      this.syncStates();
    }

    syncStates() {
      if (!this.stateBtns || this.statesEl.hidden) return;
      this.stateBtns.forEach((b, i) => {
        b.setAttribute('aria-pressed', String(i === this.si));
        b.classList.toggle('is-auto', this.autoState && i === this.si);
      });
    }

    buildTicks() {
      const v = this.variant, d = v.frames / v.fps;
      this.seekTicks.textContent = '';
      (v.segments || []).slice(1).forEach((s) => {
        const t = el('i');
        t.style.left = (100 * s.t0) / d + '%';
        this.seekTicks.appendChild(t);
      });
    }

    buildViews() {
      const v = this.variant;
      const specs = this.state.views;
      if (this.views.length !== specs.length) {
        this.viewsEl.textContent = '';
        this.views = specs.map(() => this.makeView());
      }
      this.views.forEach((view, k) => {
        const [a, b] = specs[k];
        const [ra, rb] = pairRects(v.panels[a], b ? v.panels[b] : null);
        Object.assign(view, { a, b, ra, rb });
        view.el.style.aspectRatio = ra[2] + ' / ' + ra[3];
        view.el.classList.toggle('has-split', !!b);
        view.canvas.setAttribute('aria-label', b
          ? v.desc + '. Left of the split line: ' + v.panels[a].l + '. Right: ' + v.panels[b].l + '.'
          : v.desc + ' (' + v.panels[a].l + ').');
        view.labelL.textContent = v.panels[a].l;
        view.labelL.dataset.kind = kindOf(a);
        view.labelR.hidden = !b;
        view.handle.hidden = !b;
        if (b) {
          view.labelR.textContent = v.panels[b].l;
          view.labelR.dataset.kind = kindOf(b);
          view.handle.setAttribute('aria-label', 'Split line between ' + v.panels[a].l + ' and ' + v.panels[b].l);
        }
        const tag = v.tags && v.tags[k];
        view.tag.hidden = !tag;
        view.tag.textContent = tag || '';
      });
      const ratios = this.views.map((w) => w.ra[2] / w.ra[3]);
      const feature = v.layout === 'feature' && this.views.length === 3;
      this.viewsEl.classList.toggle('is-feature', feature);
      this.viewsEl.classList.toggle('is-tiles', this.views.length > 1);
      this.viewsEl.style.setProperty('--rd-cols', ratios.map((r) => r.toFixed(4) + 'fr').join(' '));
      this.root.style.setProperty('--rd-ar', (feature ? ratios[0] * 1.5 : ratios.reduce((a, b) => a + b, 0)).toFixed(4));
      this.applySplit();
      this.layout();
    }

    makeView() {
      const view = { el: el('div', 'rd-view') };
      view.canvas = el('canvas', '', { role: 'img' });
      view.ctx = view.canvas.getContext('2d', { alpha: false });
      view.labelL = el('span', 'rd-label rd-label-l');
      view.labelR = el('span', 'rd-label rd-label-r');
      view.tag = el('span', 'rd-tag', { hidden: '' });
      view.handle = el('div', 'rd-handle', {
        role: 'slider', tabindex: '0', 'aria-orientation': 'horizontal', 'aria-valuemin': '0', 'aria-valuemax': '100',
        html: '<span class="rd-knob">' + ICON.knob + '</span>',
      });
      view.el.append(view.canvas, view.labelL, view.labelR, view.tag, view.handle);
      this.viewsEl.appendChild(view.el);
      this.bindPointer(view);
      view.handle.addEventListener('keydown', (e) => {
        const step = e.shiftKey ? 0.1 : 0.02;
        let s = this.split;
        if (e.key === 'ArrowLeft' || e.key === 'ArrowDown') s -= step;
        else if (e.key === 'ArrowRight' || e.key === 'ArrowUp') s += step;
        else if (e.key === 'PageDown') s -= 0.1;
        else if (e.key === 'PageUp') s += 0.1;
        else if (e.key === 'Home') s = 0;
        else if (e.key === 'End') s = 1;
        else return;
        e.preventDefault();
        this.setSplit(s, true);
      });
      return view;
    }

    /* ----------------------------------------------------------------------------------------- references */
    renderRefs() {
      const v = this.variant, box = this.refsBox, btn = this.refsBtn;
      if (!v.refs || !v.refs.sets.length || this.data.refs === false) { btn.hidden = true; box.hidden = true; return; }
      const shown = this.views.flatMap((w) => [w.a, w.b]);
      // with states: the panels that change with the state (on either side of the line) choose the photos
      const keysOf = (st) => st.views.flat().filter(Boolean);
      const common = v.states.length > 1 ? keysOf(v.states[0]).filter((k) => v.states.every((st) => keysOf(st).includes(k))) : [];
      const fresh = shown.filter((k) => k && !common.includes(k));
      let sets = v.states.length > 1 ? v.refs.sets.filter((s) => s.panels.some((k) => fresh.includes(k))) : [];
      if (!sets.length) sets = v.refs.sets.filter((s) => s.panels.some((k) => shown.includes(k)));
      if (!sets.length) sets = [v.refs.sets[0]];
      const seen = new Set(), items = [], held = new Map();
      for (const s of sets) {
        for (const r of s.refs) {
          if (r.held) {                              // photo not published: one text entry per label, with a count
            const key = (r.shows || r.kind) + '|' + (r.changed ? 1 : 0);
            if (!held.has(key)) held.set(key, { r, n: 0 });
            held.get(key).n += 1;
          } else if (!seen.has(r.f)) { seen.add(r.f); items.push(r); }
        }
      }
      const removed = sets.length === 1 ? sets[0].removed.filter((r) => !r.held) : [];
      btn.hidden = false;
      btn.classList.toggle('is-on', this.refsOpen);
      box.hidden = !this.refsOpen;
      if (!this.refsOpen) return;
      box.textContent = '';
      const title = sets.length === 1 && sets[0].title ? tidy(sets[0].title) : 'Reference photos given to RobotDLSS';
      box.appendChild(el('p', 'rd-refs-title', { text: title }));
      const list = el('div', 'rd-refs-list');
      const add = (r, cls, tag) => {
        const what = r.kind + (r.shows ? ': ' + r.shows : '');
        const fig = el('figure', 'rd-ref' + (cls ? ' ' + cls : ''));
        fig.appendChild(el('img', '', {
          src: v.refs.dir + r.f + '?v=' + v.refs.ver, width: r.w, height: r.h, loading: 'lazy', decoding: 'async',
          alt: 'Reference photo, ' + what + (tag ? ' (' + tag + ')' : ''),
        }));
        const cap = el('figcaption', '', { text: tidy(r.shows || r.kind) });
        if (tag) cap.appendChild(el('span', 'rd-ref-tag', { text: tag }));
        if (r.credit) cap.appendChild(el('small', 'rd-ref-credit', { text: r.credit }));
        fig.appendChild(cap);
        list.appendChild(fig);
      };
      const addHeld = ({ r, n }) => {
        const fig = el('figure', 'rd-ref is-held' + (r.changed ? ' is-changed' : ''));
        fig.appendChild(el('div', 'rd-ref-held', { text: n > 1 ? n + ' photos not shown' : 'Photo not shown' }));
        const cap = el('figcaption', '', { text: tidy(r.shows || r.kind) });
        if (r.changed) cap.appendChild(el('span', 'rd-ref-tag', { text: 'new' }));
        fig.appendChild(cap);
        list.appendChild(fig);
      };
      items.filter((r) => r.changed).forEach((r) => add(r, 'is-changed', 'new'));
      Array.from(held.values()).filter((h) => h.r.changed).forEach(addHeld);
      removed.forEach((r) => add(r, 'is-removed', 'removed'));
      items.filter((r) => !r.changed).forEach((r) => add(r, '', ''));
      Array.from(held.values()).filter((h) => !h.r.changed).forEach(addHeld);
      box.appendChild(list);
    }

    /* -------------------------------------------------------------------------------------------- drawing */
    layout() {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      let changed = false;
      for (const view of this.views) {
        const cssW = view.el.clientWidth;
        if (!cssW) continue;
        const w = Math.max(2, Math.min(Math.round(view.ra[2]), Math.ceil(cssW * dpr)));
        const h = Math.max(2, Math.round((w * view.ra[3]) / view.ra[2]));
        if (view.canvas.width !== w || view.canvas.height !== h) {
          view.canvas.width = w;
          view.canvas.height = h;
          changed = true;
        }
      }
      if (changed) this.draw();
    }

    /* Everything that follows the playhead: the state on show, the caption of the reel segment, the automatic sweep
       of the split line, the scrubber and the progress line of the tab. */
    tick(t) {
      const v = this.variant, d = this.duration();
      let phase = null;                                   // [seconds into the segment / state, its length]
      if (v.segments) {
        let i = v.segments.findIndex((s) => t >= s.t0 && t < s.t1);
        if (i < 0) i = t < v.segments[0].t0 ? 0 : v.segments.length - 1;
        const s = v.segments[i];
        phase = [t - s.t0, s.t1 - s.t0];
        if (i !== this.segi) {
          this.segi = i;
          for (const view of this.views) {
            view.tag.hidden = !s.label;
            view.tag.textContent = s.label;
            if (s.left) view.labelL.textContent = s.left;
          }
        }
      }
      if (v.states.length > 1 && this.cycle) {
        const n = v.states.length;
        if (this.autoState) {
          const i = Math.floor(t / this.cycle) % n;
          if (i !== this.si) this.setState(i, false);
        }
        phase = [t % this.cycle, this.cycle];
      }
      if (this.hint) this.hintTick();
      if (this.autoWipe && phase) {
        const hold = Math.min(0.9, phase[1] * 0.22), sweep = Math.min(1.1, phase[1] * 0.3);
        const s = 1 - ease((phase[0] - hold) / sweep);
        if (Math.abs(s - this.split) > 0.0005) { this.split = s; this.applySplit(); }
      }
      const f = d ? Math.min(1, Math.max(0, t / d)) : 0;
      this.seekFill.style.width = f * 100 + '%';
      this.seek.setAttribute('aria-valuenow', String(Math.round(f * 100)));
      this.seek.setAttribute('aria-valuetext', clock(t) + ' of ' + clock(d));
      const txt = clock(t) + ' / ' + clock(d);
      if (txt !== this.timeTxt) { this.timeTxt = txt; this.timeEl.textContent = txt; }
      const tab = this.tabs[this.vi];
      if (tab) tab.style.setProperty('--rd-p', f.toFixed(4));
    }

    /* The hint: hold the middle for HINT_WAIT s of playback, then 0.5 -> 0.2 -> 0.8 -> 0.5 in HINT_LEN s, smooth at
       both ends; then never again.  Only playback time counts (a paused or off-screen viewer waits), and the reader
       taking the line ends it. */
    hintTick() {
      const now = performance.now();
      if (this.hintLast !== null && this.video && !this.video.paused) this.hintT += Math.min(0.1, (now - this.hintLast) / 1000);
      this.hintLast = now;
      const p = (this.hintT - HINT_WAIT) / HINT_LEN;
      if (p <= 0) return;
      let s = 0.5;
      if (p < 1) {
        s = 0.5 - 0.3 * Math.sin(2 * Math.PI * ease(p));
        if (!this.hintRaf) {                    // the clip has 25 fps: redraw the swing at the display rate
          const step = () => {
            if (!this.hint || !this.video || this.video.paused) { this.hintRaf = 0; return; }
            this.draw();
            this.hintRaf = requestAnimationFrame(step);
          };
          this.hintRaf = requestAnimationFrame(step);
        }
      } else this.hint = false;
      if (Math.abs(s - this.split) > 0.0005) { this.split = s; this.applySplit(); }
    }

    draw() {
      const v = this.variant;
      let src = null, k = 1;
      if (this.videoOK && this.video.readyState >= 2) { src = this.video; this.tick(this.video.currentTime); }
      else if (this.posterImg) { src = this.posterImg; k = src.naturalWidth / v.w; }
      if (!src) return;
      for (const view of this.views) {
        const { ctx, ra: a, rb: b } = view, W = view.canvas.width, H = view.canvas.height;
        try {
          if (!b) {
            ctx.drawImage(src, a[0] * k, a[1] * k, a[2] * k, a[3] * k, 0, 0, W, H);
          } else {
            const dx = Math.round(W * this.split), f = dx / W;
            if (dx > 0) ctx.drawImage(src, a[0] * k, a[1] * k, a[2] * f * k, a[3] * k, 0, 0, dx, H);
            if (dx < W) ctx.drawImage(src, (b[0] + b[2] * f) * k, b[1] * k, b[2] * (1 - f) * k, b[3] * k, dx, 0, W - dx, H);
          }
        } catch (e) { /* a frame that is not ready yet: keep what is on the canvas */ }
      }
    }

    setSplit(s, byHand) {
      if (byHand) { this.autoWipe = false; this.hint = false; }
      this.split = Math.min(1, Math.max(0, s));
      this.applySplit();
      this.draw();
    }

    applySplit() {
      const pct = Math.round(this.split * 100);
      for (const view of this.views) {
        view.handle.style.left = this.split * 100 + '%';
        view.handle.setAttribute('aria-valuenow', String(pct));
        view.handle.setAttribute('aria-valuetext', pct + '% ' + view.labelL.textContent + ', ' + (100 - pct) + '% ' + view.labelR.textContent);
        view.labelL.classList.toggle('is-out', !!view.b && this.split < 0.14);
        view.labelR.classList.toggle('is-out', this.split > 0.86);
      }
    }

    bindPointer(view) {
      const box = view.el;
      let drag = null;
      const fromEvent = (e) => {
        const r = box.getBoundingClientRect();
        this.setSplit((e.clientX - r.left) / r.width, true);
      };
      box.addEventListener('pointerdown', (e) => {
        if (!view.b || e.button > 0) return;
        const onHandle = !!e.target.closest('.rd-handle');
        // A touch that starts off the handle may be a page scroll: wait until it moves sideways.
        drag = { id: e.pointerId, x: e.clientX, y: e.clientY, active: e.pointerType !== 'touch' || onHandle, moved: false };
        if (drag.active) {
          try { box.setPointerCapture(e.pointerId); } catch (_) { /* older browsers */ }
          if (!onHandle) fromEvent(e);
          if (e.pointerType === 'mouse') e.preventDefault();          // no text selection while dragging
        }
      });
      box.addEventListener('pointermove', (e) => {
        if (!drag || e.pointerId !== drag.id) return;
        const dx = Math.abs(e.clientX - drag.x), dy = Math.abs(e.clientY - drag.y);
        if (dx + dy > 4) drag.moved = true;
        if (!drag.active) {
          if (dx > 6 && dx > dy) {
            drag.active = true;
            try { box.setPointerCapture(e.pointerId); } catch (_) { /* older browsers */ }
          } else return;
        }
        fromEvent(e);
      });
      box.addEventListener('pointerup', (e) => { if (drag && e.pointerId === drag.id) drag = null; });
      box.addEventListener('pointercancel', (e) => { if (drag && e.pointerId === drag.id) drag = null; });
    }

    /* ---------------------------------------------------------------------------------------------- media */
    ensurePoster() {
      const v = this.variant;
      if (this.posterFor === v.name) return;
      this.posterFor = v.name;
      const img = new Image();
      img.decoding = 'async';
      img.onload = () => {
        if (this.variant !== v) return;
        this.posterImg = img;
        if (!this.videoOK) this.draw();
      };
      img.onerror = () => { this.posterFor = null; };
      img.src = v.poster;
    }

    makeVideo() {
      const video = el('video', 'rd-video', { muted: '', playsinline: '', 'webkit-playsinline': '', 'aria-hidden': 'true', tabindex: '-1', disableremoteplayback: '' });
      video.muted = true;
      video.defaultMuted = true;
      video.playsInline = true;
      video.loop = false;
      video.preload = 'auto';
      video.disablePictureInPicture = true;
      video.addEventListener('loadeddata', () => {
        if (this.pendingTime) {
          try { video.currentTime = Math.min(this.pendingTime, Math.max(0, video.duration - 0.05)); } catch (_) { /* not seekable yet */ }
        }
        this.pendingTime = null;
        this.videoOK = true;
        this.failed = false;
        this.watchFrames(true);
        this.draw();
        this.syncUI();
      });
      video.addEventListener('seeked', () => this.draw());
      video.addEventListener('play', () => { this.watchFrames(false); this.syncUI(); });
      video.addEventListener('pause', () => this.syncUI());
      video.addEventListener('ended', () => this.onEnded());
      video.addEventListener('error', () => {
        if (!this.hasSrc) return;
        this.videoOK = false;
        this.failed = true;
        this.draw();
        this.syncUI();
      });
      this.stage.appendChild(video);
      this.video = video;
    }

    /* The end of a clip: the next tab takes over (a viewer with one clip starts again). */
    onEnded() {
      const n = this.data.variants.length;
      const pinned = this.cycle > 0 && !this.autoState;      // the reader chose a state: stay on this clip
      if (n > 1 && this.data.advance !== false && this.visible && !this.userPaused && !pinned) {
        this.setVariant((this.vi + 1) % n, true);
        return;
      }
      try { this.video.currentTime = 0; } catch (_) { /* ignore */ }
      if (!this.userPaused) this.play();
    }

    /* Redraw the canvas for every new video frame: requestVideoFrameCallback where it exists, otherwise once per
       animation frame while the video plays. */
    watchFrames(restart) {
      const video = this.video;
      if (HAS_RVFC) {
        if (this.vfc && !restart) return;
        if (this.vfc) video.cancelVideoFrameCallback(this.vfc);
        const step = () => { this.draw(); this.vfc = video.requestVideoFrameCallback(step); };
        this.vfc = video.requestVideoFrameCallback(step);
      } else {
        if (this.raf) return;
        const step = () => {
          if (video.paused || video.ended) { this.raf = 0; return; }
          this.draw();
          this.raf = requestAnimationFrame(step);
        };
        this.raf = requestAnimationFrame(step);
      }
    }

    play() {
      if (!this.video) this.makeVideo();
      const video = this.video;
      if (!this.hasSrc) {
        this.videoOK = false;
        this.pendingTime = this.resumeAt || null;
        video.src = this.variant.src;
        this.hasSrc = true;
      }
      if (!video.paused) return;
      if (video.ended) { try { video.currentTime = 0; } catch (_) { /* ignore */ } }
      const p = video.play();
      if (p && p.catch) {
        p.catch((err) => {
          if (err && err.name === 'NotAllowedError') {       // autoplay refused (e.g. iOS low-power mode)
            this.userPaused = true;
            this.syncUI();
          }
        });
      }
    }

    pause() {
      if (this.video && !this.video.paused) this.video.pause();
    }

    unload() {
      if (!this.hasSrc) return;
      this.resumeAt = this.video.currentTime;
      this.video.pause();
      this.hasSrc = false;
      this.videoOK = false;
      this.video.removeAttribute('src');
      this.video.load();
    }

    togglePlay() {
      const playing = this.video && !this.video.paused;
      this.userPaused = playing;
      this.pinned = playing ? 0 : performance.now();
      if (playing) this.pause();
      schedule();
      this.syncUI();
    }

    syncUI() {
      const playing = !!this.video && !this.video.paused;
      this.playBtn.innerHTML = playing ? ICON.pause : ICON.play;
      this.playBtn.setAttribute('aria-label', playing ? 'Pause video' : 'Play video');
      this.frame.classList.toggle('is-paused', this.userPaused && !playing);
      this.root.classList.toggle('is-failed', !!this.failed);
      this.failNote.hidden = !this.failed;
    }
  }

  /* ------------------------------------------------------------------------------------------------ scheduler */
  let queued = false;
  function schedule() {
    if (queued) return;
    queued = true;
    requestAnimationFrame(() => { queued = false; run(); });
  }

  function run() {
    const vh = window.innerHeight, now = performance.now();
    const want = [];
    for (const v of viewers) {
      if (!v.near || document.hidden) { v.visible = false; v.pause(); continue; }
      v.ensurePoster();
      const r = v.stage.getBoundingClientRect();
      const overlap = Math.min(r.bottom, vh) - Math.max(r.top, 0);
      v.visible = overlap >= Math.min(r.height, vh) * 0.3;
      v.dist = Math.abs((r.top + r.bottom) / 2 - vh / 2);
      if (v.visible) v.lastVisible = now;
      if (v.visible && !v.userPaused) want.push(v); else v.pause();
    }
    want.sort((a, b) => (b.pinned - a.pinned) || (a.dist - b.dist));
    const n = maxPlaying();
    want.forEach((v, i) => (i < n ? v.play() : v.pause()));
    const loaded = viewers.filter((v) => v.hasSrc);
    const idle = loaded.filter((v) => !v.visible).sort((a, b) => a.lastVisible - b.lastVisible);
    for (let i = 0; i < loaded.length - MAX_LOADED && i < idle.length; i++) idle[i].unload();
  }

  function init() {
    const roots = document.querySelectorAll('[data-rd]');
    if (!roots.length) return;
    roots.forEach((r) => {
      try { viewers.push(new Viewer(r)); } catch (e) { console.error('viewer failed', r.id, e); }
    });
    const byStage = new Map(viewers.map((v) => [v.stage, v]));
    if ('IntersectionObserver' in window) {
      const io = new IntersectionObserver((entries) => {
        for (const e of entries) byStage.get(e.target).near = e.isIntersecting;
        schedule();
      }, { rootMargin: '400px 0px', threshold: 0 });
      viewers.forEach((v) => io.observe(v.stage));
    } else {
      viewers.forEach((v) => { v.near = true; });
    }
    window.addEventListener('scroll', schedule, { passive: true });
    window.addEventListener('resize', schedule, { passive: true });
    document.addEventListener('visibilitychange', schedule);
    schedule();
    window.__rdViewers = viewers;                                   // handy in the console and for the page tests
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
})();
