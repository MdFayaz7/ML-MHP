// Flood page logic (Live vs Demo API, map, search, table)
(() => {
  const cfg = window.PAGE_CONFIG || {};
  const liveBtn = document.getElementById("liveModeBtn");
  const demoBtn = document.getElementById("demoModeBtn");
  const modeInfo = document.getElementById("modeInfo");
  const statusEl = document.getElementById("status");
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
      modeInfo.textContent = "Mode: Live Prediction | Data: 5-day forecast from OpenWeather API";
    } else {
      demoBtn.classList.add("active");
      liveBtn.classList.remove("active");
      modeInfo.textContent = "Mode: Demo API | Data: Last 30 days from India Flood Dataset";
    }
  }

  function setStatus(text, isError) {
    statusEl.textContent = text;
    statusEl.className = isError ? "error-msg" : "";
  }

  function setTableLoading() {
    const tbody = document.querySelector("#forecast-table tbody");
    tbody.innerHTML = '<tr><td colspan="4" class="loading">Loading forecast…</td></tr>';
    tbody.parentElement.classList.add("empty");
  }

  function renderForecastTable(data) {
    const tbody = document.querySelector("#forecast-table tbody");
    tbody.parentElement.classList.remove("empty");

    if (!data || !data.forecast || data.forecast.length === 0) {
      tbody.innerHTML = '<tr><td colspan="4">No forecast data available.</td></tr>';
      return;
    }

    tbody.innerHTML = data.forecast
      .map((row) => {
        const riskClass = row.flood_risk === "HIGH" ? "risk-high" : "risk-low";
        return (
          "<tr>" +
          "<td>" + row.day + "</td>" +
          "<td>" + row.date + "</td>" +
          "<td>" + row.predicted_rainfall_mm + "</td>" +
          '<td class="risk-cell ' + riskClass + '">' + row.flood_risk + "</td>" +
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

    setStatus("Loading flood forecast…", false);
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
        const isHigh = !!(data.forecast && data.forecast.some((d) => d.flood_risk === "HIGH"));
        const iconColor = isHigh ? "red" : "green";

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
          .bindPopup("<b>" + (data.place_name || lat + ", " + lon) + "</b><br>Forecast loaded.")
          .openPopup();

        const modeText = data.mode === "demo" ? " (Demo API)" : "";
        setStatus((data.place_name || (lat + ", " + lon)) + " — forecast loaded" + modeText + ".", false);
        renderForecastTable(data);

        if (isHigh && typeof window.showDeviceAlert === "function") {
          window.showDeviceAlert(
            "High flood risk detected for " + (data.place_name || (lat + ", " + lon)) + ". Tap to focus the map.",
            "danger",
            { requestNotificationPermission: true, title: "Flood Alert", scrollToId: "map" }
          );
        }
      })
      .catch((err) => {
        setStatus("Error: " + (err.message || "Could not load forecast."), true);
        const tbody = document.querySelector("#forecast-table tbody");
        tbody.innerHTML =
          '<tr><td colspan="4" class="error-msg">' +
          (err.message || "Failed to load data.") +
          "</td></tr>";
        tbody.parentElement.classList.add("empty");
        if (marker) marker.bindPopup("Error: " + (err.message || "Failed to load."));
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

  // Init default mode
  setMode("live");

  // If user is logged in and has a preferred location, use it as the default.
  if (preferred && Number.isFinite(Number(preferred.lat)) && Number.isFinite(Number(preferred.lon))) {
    if (preferred.name) searchBox.value = preferred.name;
    showLocation(Number(preferred.lat), Number(preferred.lon));
  }
})();

