/* Fade the page out before internal navigation; the next page fades in via CSS. */
(function () {
  var fade = document.getElementById('page-fade');
  if (!fade) return;

  var reduce = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  // Returning via back/forward cache: reset the overlay and replay the fade-in.
  window.addEventListener('pageshow', function (e) {
    if (e.persisted) fade.classList.remove('is-leaving');
  });

  function isInternalNav(a) {
    if (!a) return false;
    var href = a.getAttribute('href');
    if (!href || href.charAt(0) === '#') return false;
    if (a.hasAttribute('download')) return false;
    if (a.target && a.target !== '_self') return false;
    var url;
    try {
      url = new URL(a.href, location.href);
    } catch (err) {
      return false;
    }
    if (url.origin !== location.origin) return false;
    if (url.pathname === location.pathname && url.search === location.search) return false;
    return true;
  }

  document.addEventListener('click', function (e) {
    if (e.defaultPrevented || e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
    var a = e.target && e.target.closest ? e.target.closest('a') : null;
    if (!isInternalNav(a)) return;
    e.preventDefault();
    if (reduce) {
      location.href = a.href;
      return;
    }
    fade.classList.add('is-leaving');
    window.setTimeout(function () {
      location.href = a.href;
    }, 190);
  }, false);
})();
