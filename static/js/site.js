/* Small page behaviours: theme toggle, section marker of the navigation, copy buttons, "copy page as Markdown". No dependencies. */
(() => {
  'use strict';
  const root = document.documentElement;

  /* ---- theme: follows the system until the reader picks one; the choice is remembered */
  const systemDark = window.matchMedia('(prefers-color-scheme: dark)');
  const current = () => root.dataset.theme || (systemDark.matches ? 'dark' : 'light');
  function paintToggle(btn) {
    const next = current() === 'dark' ? 'light' : 'dark';
    btn.setAttribute('aria-label', 'Switch to ' + next + ' theme');
    btn.setAttribute('title', 'Switch to ' + next + ' theme');
  }
  document.querySelectorAll('[data-theme-toggle]').forEach((btn) => {
    paintToggle(btn);
    btn.addEventListener('click', () => {
      const next = current() === 'dark' ? 'light' : 'dark';
      root.dataset.theme = next;
      try { localStorage.setItem('rd-theme', next); } catch (e) { /* private mode */ }
      paintToggle(btn);
    });
    systemDark.addEventListener('change', () => paintToggle(btn));
  });

  /* ---- navigation: the link of the section on screen is marked; the bar gets a line once the page scrolled */
  const nav = document.querySelector('.nav');
  const spy = Array.from(document.querySelectorAll('.nav a[data-spy]'))
    .map((a) => ({ a, sec: document.getElementById(a.getAttribute('href').slice(1)) }))
    .filter((x) => x.sec);
  if (nav) {
    let queued = false;
    const update = () => {
      queued = false;
      nav.classList.toggle('is-stuck', window.scrollY > 8);
      if (!spy.length) return;
      const line = window.innerHeight * 0.38;                 // a section is "on" once its top passed this line
      let on = null;
      for (const x of spy) if (x.sec.getBoundingClientRect().top <= line) on = x;
      const atEnd = window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 4;
      const last = spy[spy.length - 1];
      if (atEnd && last.sec.getBoundingClientRect().top < window.innerHeight) on = last;
      for (const x of spy) {
        if (x === on) x.a.setAttribute('aria-current', 'true'); else x.a.removeAttribute('aria-current');
      }
    };
    const ask = () => { if (!queued) { queued = true; requestAnimationFrame(update); } };
    window.addEventListener('scroll', ask, { passive: true });
    window.addEventListener('resize', ask, { passive: true });
    update();
  }

  /* ---- copy to clipboard */
  async function copyText(text) {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch (e) {
      const ta = document.createElement('textarea');
      ta.value = text;
      ta.setAttribute('readonly', '');
      ta.style.cssText = 'position:fixed;top:0;left:0;opacity:0';
      document.body.appendChild(ta);
      ta.select();
      let ok = false;
      try { ok = document.execCommand('copy'); } catch (_) { ok = false; }
      ta.remove();
      return ok;
    }
  }
  function flash(btn, ok) {
    const old = btn.dataset.label || btn.textContent;
    btn.dataset.label = old;
    btn.textContent = ok ? 'Copied' : 'Copy failed';
    btn.classList.toggle('is-done', ok);
    clearTimeout(btn._t);
    btn._t = setTimeout(() => { btn.textContent = old; btn.classList.remove('is-done'); }, 1600);
  }

  // every code block gets a copy button
  document.querySelectorAll('.prose pre, pre[data-copy]').forEach((pre) => {
    if (pre.closest('.agent')) return;
    const wrap = document.createElement('div');
    wrap.className = 'code';
    pre.parentNode.insertBefore(wrap, pre);
    wrap.appendChild(pre);
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'copy';
    btn.textContent = 'Copy';
    btn.setAttribute('aria-label', 'Copy code');
    wrap.appendChild(btn);
    btn.addEventListener('click', async () => flash(btn, await copyText(pre.innerText.replace(/\n$/, ''))));
  });

  // the agent-prompt box: the button copies the text of the box it sits in
  document.querySelectorAll('.agent .copy').forEach((btn) => {
    btn.addEventListener('click', async () => {
      const text = btn.closest('.agent').querySelector('.agent-text').innerText.trim();
      flash(btn, await copyText(text));
    });
  });

  // short clips (video[data-autoplay]): play muted while on screen; with prefers-reduced-motion only on request
  const still = window.matchMedia('(prefers-reduced-motion: reduce)');
  document.querySelectorAll('video[data-autoplay]').forEach((v) => {
    if (!('IntersectionObserver' in window)) return;
    new IntersectionObserver((entries) => entries.forEach((e) => {
      if (e.isIntersecting && !still.matches) v.play().catch(() => {});
      else if (!e.isIntersecting) v.pause();
    }), { threshold: 0.35 }).observe(v);
  });

  // docs: copy the Markdown source of the page
  document.querySelectorAll('[data-copy-md]').forEach((btn) => {
    btn.addEventListener('click', async () => {
      try {
        const res = await fetch(btn.dataset.copyMd, { cache: 'no-cache' });
        if (!res.ok) throw new Error(String(res.status));
        flash(btn, await copyText(await res.text()));
      } catch (e) {
        flash(btn, false);
      }
    });
  });
})();
