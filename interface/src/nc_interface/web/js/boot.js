// Runs before the first paint (a classic script, not a module): colour scheme and language
// from the last visit, so the page does not flash in the wrong theme or language; and the note
// of a page whose module scripts did not run.
(function () {
  var root = document.documentElement;
  try {
    var theme = localStorage.getItem('nc.theme');
    if (theme === 'light' || theme === 'dark') root.setAttribute('data-theme', theme);
  } catch (e) {
    /* storage unavailable */
  }
  var lang = null;
  try {
    lang = localStorage.getItem('nc.lang');
  } catch (e) {
    lang = null;
  }
  if (lang !== 'de' && lang !== 'en') {
    lang = String(navigator.language || 'en').toLowerCase().indexOf('de') === 0 ? 'de' : 'en';
  }
  root.lang = lang;
  root.className += ' js';
  // index.html's note for a page whose scripts did not run (app.js removes it when it runs).  Module
  // scripts run before DOMContentLoaded: a note still there then means that they failed, and it shows
  // at once.  A module that never arrives holds DOMContentLoaded back: after 8 s the note shows, saying
  // that the scripts take long (styles.css).
  var loaded = false;
  document.addEventListener('DOMContentLoaded', function () {
    loaded = true;
    if (document.getElementById('boot-fallback')) root.className += ' boot-failed';
  });
  setTimeout(function () {
    if (!loaded && document.getElementById('boot-fallback')) root.className += ' boot-slow';
  }, 8000);
})();
