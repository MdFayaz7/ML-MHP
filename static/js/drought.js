// Drought page logic (Live vs Demo API, 1-month ahead, map, search, risk summary)
(() => {
  const cfg = window.PAGE_CONFIG || {};
  const liveBtn = document.getElementById("liveModeBtn");
  const demoBtn = document.getElementById("demoModeBtn");
  const modeInfo = document.getElementById("modeInfo");
  const statusEl = document.getElementById("status");
  const riskEl = document.getElementById("riskLevel");
  const myLocBtn = document.getElementById("btnMyLocation");
  const searchBox = document.getElementById("searchBox");
  const searchResults = document.getElementById("searchResults");

  let marker = null;
  let debounceTimer = null;
  let currentMode = "live"; // live | demo

  const preferred = window.PREFERRED_LOCATION || null;

  function setMode(mode) {
    currentMode = mode;
    if (mode === "live") {
      liveBtn.classList.add("active");
      demoBtn.classList.remove("active");
      modeInfo.textContent = "Mode: Live Prediction | Data: Historical trends (past 30 days) → Forecast 1 month ahead";
    } else {
      demoBtn.classList.add("active");
      liveBtn.classList.remove("active");
      modeInfo.textContent = "Mode: Demo API | Data: Last 100 days from Soil Dataset → Forecast 1 month ahead";
    }
  }

  function setStatus(text, isError) {
    statusEl.textContent = text;
    statusEl.className = isError ? "error-msg" : "";
  }

  function setRiskLevel(risk) {
    if (!riskEl) return;
    if (!risk) {
      riskEl.textContent = "";
      riskEl.className = "risk-summary";
      return;
    }
    const cls = risk === "HIGH" ? "high" : "low";
    riskEl.textContent = "Risk level: " + risk;
    riskEl.className = "risk-summary " + cls;
  }

  function setTableLoading() {
    const tbody = document.querySelector("#forecast-table tbody");
    tbody.innerHTML = '<tr><td colspan="3" class="loading">Loading drought forecast (1 month ahead)…</td></tr>';
    tbody.parentElement.classList.add("empty");
  }

  function renderForecastTable(data) {
    const tbody = document.querySelector("#forecast-table tbody");
    tbody.parentElement.classList.remove("empty");

    if (!data || !data.forecast || data.forecast.length === 0) {
      tbody.innerHTML = '<tr><td colspan="3">No forecast data available.</td></tr>';
      setRiskLevel("");
      return;
    }

    const overallRisk = data.forecast.some((row) => row.drought_risk === "HIGH") ? "HIGH" : "LOW";
    setRiskLevel(overallRisk);

    tbody.innerHTML = data.forecast
      .map((row) => {
        return (
          "<tr>" +
          "<td>" + row.day + "</td>" +
          "<td>" + row.date + "</td>" +
          "<td>" + row.predicted_rainfall_mm + "</td>" +
          "</tr>"
        );
      })
      .join("");
  }

  // Leaflet map
  const map = L.map("map").setView([20, 77], 5);
  L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
    attribution: "&copy; OpenStreetMap contributors",
  }).addTo(map);

  function showLocation(lat, lon) {
    if (marker) map.removeLayer(marker);

    map.setView([lat, lon], 12);
    marker = L.marker([lat, lon]).addTo(map).bindPopup("Loading…").openPopup();

    setStatus("Loading drought forecast (1 month ahead)…", false);
    setTableLoading();

    const apiEndpoint = currentMode === "demo" ? cfg.demoUrl : cfg.predict5dayUrl;
    fetch(apiEndpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ lat, lon }),
    })
      .then((res) => {
        if (!res.ok) {
          return res.json().then((err) => {
            throw new Error(err.error || err.detail || "Request failed");
          });
        }
        return res.json();
      })
      .then((data) => {
        const overallRisk =
          data.forecast && data.forecast.some((d) => d.drought_risk === "HIGH") ? "HIGH" : "LOW";
        const iconColor = overallRisk === "HIGH" ? "red" : "green";

        if (marker) map.removeLayer(marker);
        marker = L.marker([lat, lon], {
          icon: L.icon({
            iconUrl:
              "https://raw.githubusercontent.com/pointhi/leaflet-color-markers/master/img/marker-icon-" +
              iconColor +
              ".png",
            shadowUrl: "https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.3.4/images/marker-shadow.png",
            iconSize: [25, 41],
            iconAnchor: [12, 41],
            popupAnchor: [1, -34],
            shadowSize: [41, 41],
          }),
        })
          .addTo(map)
          .on("click", function () {
            showLocation(lat, lon);
          })
          .bindPopup(
            "<b>" +
            (data.place_name || lat + ", " + lon) +
            "</b><br>Risk level: " +
            overallRisk +
            "<br>Drought forecast (1 month ahead) loaded."
          )
          .openPopup();

        const modeText = data.mode === "demo" ? " (Demo API)" : "";
        const horizonText = data.prediction_horizon ? " (" + data.prediction_horizon + ")" : "";
        setStatus(
          (data.place_name || lat + ", " + lon) + " — Drought forecast loaded" + horizonText + modeText + ".",
          false
        );
        renderForecastTable(data);

        if (overallRisk === "HIGH" && typeof window.showDeviceAlert === "function") {
          window.showDeviceAlert(
            "High drought risk predicted for " + (data.place_name || (lat + ", " + lon)) + " (1 month ahead). Tap to focus the map.",
            "warning",
            { requestNotificationPermission: true, title: "Drought Alert", scrollToId: "map" }
          );
        }
      })
      .catch((err) => {
        setStatus("Error: " + (err.message || "Could not load forecast."), true);
        const tbody = document.querySelector("#forecast-table tbody");
        tbody.innerHTML =
          '<tr><td colspan="3" class="error-msg">' +
          (err.message || "Failed to load data.") +
          "</td></tr>";
        tbody.parentElement.classList.add("empty");
        if (marker) marker.bindPopup("Error: " + (err.message || "Failed to load."));
        setRiskLevel("");
      });
  }

  function getLocation() {
    if (!navigator.geolocation) {
      setStatus("Geolocation is not supported by this browser.", true);
      return;
    }
    navigator.geolocation.getCurrentPosition(
      (pos) => showLocation(pos.coords.latitude, pos.coords.longitude),
      (err) => setStatus("Geolocation error: " + err.message, true)
    );
  }

  // Search autocomplete
  function renderSearchResults(places) {
    searchResults.innerHTML = "";
    if (!places || places.length === 0) {
      searchResults.innerHTML = "<div>No results found</div>";
      return;
    }
    places.forEach((place) => {
      const div = document.createElement("div");
      div.textContent = place.name;
      div.onclick = function () {
        searchResults.innerHTML = "";
        searchBox.value = place.name;
        showLocation(place.lat, place.lon);
      };
      searchResults.appendChild(div);
    });
  }

  searchBox.addEventListener("input", function () {
    clearTimeout(debounceTimer);
    const q = searchBox.value.trim();
    if (q.length < 2) {
      searchResults.innerHTML = "";
      return;
    }
    debounceTimer = setTimeout(function () {
      fetch(cfg.searchUrl + "?q=" + encodeURIComponent(q))
        .then((res) => res.json())
        .then(renderSearchResults)
        .catch(() => {
          searchResults.innerHTML = "<div>Search failed. Try again.</div>";
        });
    }, 400);
  });

  // Wire events
  liveBtn.addEventListener("click", () => setMode("live"));
  demoBtn.addEventListener("click", () => setMode("demo"));
  myLocBtn.addEventListener("click", getLocation);
  map.on("click", (e) => showLocation(e.latlng.lat, e.latlng.lng));

  setMode("live");

  // If user is logged in and has a preferred location, use it as the default.
  if (preferred && Number.isFinite(Number(preferred.lat)) && Number.isFinite(Number(preferred.lon))) {
    if (preferred.name) searchBox.value = preferred.name;
    showLocation(Number(preferred.lat), Number(preferred.lon));
  }
})();

