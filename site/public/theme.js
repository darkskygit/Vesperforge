// Applies the saved color theme before the page paints, so it never flashes. Dark unless light
// was chosen, or "system" was chosen and the system is light. The theme switch writes the choice.
(function () {
  var t
  try { t = localStorage.getItem("vesperforge-theme") } catch (e) {}
  var light = t === "light" || (t === "system" && matchMedia("(prefers-color-scheme: light)").matches)
  var r = document.documentElement
  r.dataset.theme = light ? "light" : "dark"
  r.dataset.themeChoice = t === "light" || t === "system" ? t : "dark"
  var m = document.querySelector('meta[name="theme-color"]')
  if (m) m.setAttribute("content", light ? "#f9fafb" : "#0b0c0e")
})()
