// Progressive enhancement only: the page works without this script.
document.addEventListener("DOMContentLoaded", function () {
  // Choosing a sample shows its text in the box so the person can read it before submitting.
  // It also sets the date to one inside that letter's appeal window, which the person can change.
  var select = document.getElementById("sample_id");
  var box = document.getElementById("letter");
  var today = document.getElementById("today");
  if (select) {
    select.addEventListener("change", function () {
      var opt = select.options[select.selectedIndex];
      if (!opt) return;
      if (box && opt.dataset.text !== undefined) box.value = opt.dataset.text;
      if (today && opt.dataset.today) today.value = opt.dataset.today;
    });
  }

  // "Copy the draft" appears only where the browser can copy to the clipboard.
  var copy = document.getElementById("copy-draft");
  var draft = document.getElementById("draft-text");
  var status = document.getElementById("copy-status");
  if (copy && draft && navigator.clipboard && window.isSecureContext) {
    copy.hidden = false;
    copy.addEventListener("click", function () {
      navigator.clipboard.writeText(draft.innerText).then(function () {
        copy.textContent = "Copied";
        if (status) status.textContent = "The draft was copied.";
        setTimeout(function () { copy.textContent = "Copy the draft"; }, 2500);
      }, function () {
        if (status) status.textContent = "Copying didn't work. Select the text and copy it instead.";
      });
    });
  }
});
