(function () {
  // Reveal blocks as they scroll into view.
  var items = document.querySelectorAll(".reveal");
  if ("IntersectionObserver" in window && !window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
    var io = new IntersectionObserver(
      function (entries) {
        entries.forEach(function (e) {
          if (e.isIntersecting) {
            e.target.classList.add("in");
            io.unobserve(e.target);
          }
        });
      },
      { threshold: 0.15 }
    );
    items.forEach(function (el, i) {
      el.style.setProperty("--d", (i % 4) * 70 + "ms");
      io.observe(el);
    });
  } else {
    items.forEach(function (el) {
      el.classList.add("in");
    });
  }

  // Interactive energy chart.
  var dataEl = document.getElementById("data");
  var plot = document.getElementById("plot");
  if (!dataEl || !plot) return;
  var D = JSON.parse(dataEl.textContent);
  var LO = -40;
  var HI = 160;
  var state = { base: "nb", task: 4 };
  var pos = function (v) {
    return ((v - LO) / (HI - LO)) * 100;
  };
  var fmt = function (v) {
    if (Math.abs(v) < 0.05) return "0.0%";
    var s = Math.abs(v) >= 9.5 ? Math.round(v) : v.toFixed(1);
    return (v > 0 ? "+" : "") + s + "%";
  };
  var bandLo = -Math.min.apply(null, D.gap);
  var bandHi = Math.min.apply(null, D.gap);

  var rows = D.keys.map(function (key, i) {
    var row = document.createElement("div");
    row.className = "crow";
    row.innerHTML =
      '<span class="clab"></span><span class="ctrack"><span class="band"></span><span class="zero"></span><span class="cbar"></span></span><span class="cval"></span>';
    var lab = row.querySelector(".clab");
    lab.textContent = D.labels[i];
    var sub = document.createElement("small");
    sub.textContent = D.desc[i];
    lab.appendChild(sub);
    var band = row.querySelector(".band");
    band.style.left = pos(bandLo) + "%";
    band.style.width = pos(bandHi) - pos(bandLo) + "%";
    row.querySelector(".zero").style.left = pos(0) + "%";
    plot.appendChild(row);
    return row;
  });

  var axis = document.createElement("div");
  axis.className = "crow axisrow";
  axis.innerHTML = '<span class="clab"></span><span class="ctrack axis"></span><span class="cval"></span>';
  [-25, 0, 50, 100, 150].forEach(function (t) {
    var tick = document.createElement("span");
    tick.className = "tick";
    tick.style.left = pos(t) + "%";
    tick.textContent = (t > 0 ? "+" : "") + t + "%";
    axis.querySelector(".axis").appendChild(tick);
  });
  plot.appendChild(axis);

  function draw() {
    rows.forEach(function (row, i) {
      var v = D[state.base][D.keys[i]][state.task];
      var bar = row.querySelector(".cbar");
      var left = pos(Math.min(v, 0));
      var width = Math.max(Math.abs(v) / (HI - LO) * 100, 0.4);
      bar.style.left = left + "%";
      bar.style.width = width + "%";
      bar.className = "cbar " + (v < 0 ? "down" : "up");
      var val = row.querySelector(".cval");
      val.textContent = fmt(v);
      val.className = "cval " + (v < 0 ? "down" : "up");
    });
  }

  document.querySelectorAll("#chart .seg").forEach(function (seg) {
    seg.addEventListener("click", function (ev) {
      var btn = ev.target.closest("button");
      if (!btn) return;
      seg.querySelectorAll("button").forEach(function (b) {
        b.setAttribute("aria-pressed", b === btn ? "true" : "false");
      });
      var group = seg.getAttribute("data-group");
      state[group] = group === "task" ? parseInt(btn.getAttribute("data-v"), 10) : btn.getAttribute("data-v");
      draw();
    });
  });

  // Start from zero, then grow to the first values when the chart is seen.
  var chart = document.getElementById("chart");
  var started = false;
  function start() {
    if (started) return;
    started = true;
    draw();
  }
  if ("IntersectionObserver" in window) {
    new IntersectionObserver(function (entries, obs) {
      if (entries[0].isIntersecting) {
        start();
        obs.disconnect();
      }
    }, { threshold: 0.25 }).observe(chart);
  } else {
    start();
  }
})();
