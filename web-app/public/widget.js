(function () {
  if (typeof window === "undefined" || window.__SMILE_SIM_WIDGET_LOADED__) {
    return;
  }
  window.__SMILE_SIM_WIDGET_LOADED__ = true;

  var scriptEl =
    document.currentScript ||
    document.querySelector('script[src*="widget.js"]');

  var clinicSlug =
    (scriptEl && scriptEl.getAttribute("data-clinic")) || "bright-smile-dental";
  var brandColor =
    (scriptEl && scriptEl.getAttribute("data-color")) || "#2347E8";
  var buttonLabel =
    (scriptEl && scriptEl.getAttribute("data-label")) || "Try Smile Simulator";

  var scriptSrc = (scriptEl && scriptEl.getAttribute("src")) || "";
  var baseOrigin = window.location.origin;
  try {
    if (scriptSrc.indexOf("http") === 0) {
      baseOrigin = new URL(scriptSrc).origin;
    }
  } catch (_e) {}

  var simulatorUrl =
    baseOrigin + "/s/" + encodeURIComponent(clinicSlug) + "?embed=1";

  var launcher = document.createElement("button");
  launcher.type = "button";
  launcher.innerText = buttonLabel;
  launcher.setAttribute("aria-label", "Open Ivora AI Smile Simulator");
  launcher.style.cssText = [
    "position:fixed",
    "right:24px",
    "bottom:24px",
    "z-index:999998",
    "background:" + brandColor,
    "color:#ffffff",
    "border:none",
    "border-radius:9999px",
    "padding:13px 24px",
    "font-family:'Switzer',system-ui,-apple-system,sans-serif",
    "font-size:13.5px",
    "font-weight:500",
    "cursor:pointer",
    "box-shadow:0 12px 30px rgba(35,71,232,0.32)",
    "transition:transform 0.18s ease",
  ].join(";");

  var overlay = document.createElement("div");
  overlay.style.cssText = [
    "position:fixed",
    "inset:0",
    "z-index:999999",
    "display:none",
    "align-items:center",
    "justify-content:center",
    "background:rgba(10,16,32,0.62)",
    "backdrop-filter:blur(4px)",
    "padding:14px",
  ].join(";");

  var modal = document.createElement("div");
  modal.style.cssText = [
    "position:relative",
    "width:100%",
    "max-width:480px",
    "height:min(780px,92vh)",
    "background:#EDF1F6",
    "border-radius:28px",
    "overflow:hidden",
    "box-shadow:0 28px 70px rgba(10,16,32,0.32)",
  ].join(";");

  var closeBtn = document.createElement("button");
  closeBtn.type = "button";
  closeBtn.innerHTML = "&times;";
  closeBtn.style.cssText = [
    "position:absolute",
    "top:14px",
    "right:14px",
    "z-index:10",
    "width:32px",
    "height:32px",
    "border-radius:9999px",
    "border:none",
    "background:#0A1020",
    "color:#F4F7FB",
    "font-size:18px",
    "cursor:pointer",
  ].join(";");

  var iframe = document.createElement("iframe");
  iframe.title = "Ivora Dental AI Smile Simulator";
  iframe.allow = "camera; clipboard-write";
  iframe.style.cssText = "width:100%;height:100%;border:0;";

  launcher.onclick = function () {
    if (!iframe.src) iframe.src = simulatorUrl;
    overlay.style.display = "flex";
  };

  function closeModal() {
    overlay.style.display = "none";
  }

  closeBtn.onclick = closeModal;
  overlay.onclick = function (e) {
    if (e.target === overlay) closeModal();
  };

  modal.appendChild(closeBtn);
  modal.appendChild(iframe);
  overlay.appendChild(modal);
  document.body.appendChild(launcher);
  document.body.appendChild(overlay);
})();
