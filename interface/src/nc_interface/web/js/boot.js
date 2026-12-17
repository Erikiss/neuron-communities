// Runs before the first paint (a classic script, not a module): colour scheme and language
// from the last visit, so the page does not flash in the wrong theme or language.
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
})();
