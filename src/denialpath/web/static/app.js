// Progressive enhancement only: the form works without this script.
// Choosing a sample shows its text in the box so the person can read it before submitting.
document.addEventListener("DOMContentLoaded", function () {
  var select = document.getElementById("sample_id");
  var box = document.getElementById("letter");
  if (!select || !box) return;
  select.addEventListener("change", function () {
    var opt = select.options[select.selectedIndex];
    if (opt && opt.dataset.text !== undefined) box.value = opt.dataset.text;
  });
});
