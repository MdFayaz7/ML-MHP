// Earthquake page logic (map, search, parameters, risk zone circle)
(() => {
  const cfg = window.PAGE_CONFIG || {};
  const statusEl = document.getElementById("status");
  const myLocBtn = document.getElementById("btnMyLocation");
  const searchBox = document.getElementById("searchBox");
  const searchResults = document.getElementById("searchResults");

  let marker = null;
  let radiusCircle = null;
  let debounceTimer = null;
  const preferred = window.PREFERRED_LOCATION || null;

  function setStatus(text, isError) {
    statusEl.textContent = text;
    statusEl.className = isError ? "error-msg" : "";
  }

  function getParams() {
    return {
      radius_km: parseInt(document.getElementById("radiusKm").value, 10) || 200,
      min_mag: parseFloat(document.getElementById("minMag").value) || 2,
      days_back: parseInt(document.getElementById("daysBack").value, 10) || 150,
    };
  }

  const map = L.map("map").setView([20, 77], 5);
  L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
    attribution: "&copy; OpenStreetMap contributors",
  }).addTo(map);

  function showLocation(lat, lon) {
    if (marker) map.removeLayer(marker);
    if (radiusCircle) map.removeLayer(radiusCircle);

    map.setView([lat, lon], 8);
    marker = L.marker([lat, lon]).addTo(map).bindPopup("Loading…").openPopup();

    const params = getParams();
    setStatus("Loading earthquake data…", false);

    fetch(cfg.predictUrl, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ lat, lon, ...params }),
    })
      .then((res) => {
        if (!res.ok) {
          return res.json().then((err) => {
            throw new Error(err.error || "Request failed");
          });
        }
        return res.json();
      })
      .then((data) => {
        const color = data.zone_color || "green";

        if (marker) map.removeLayer(marker);
        if (radiusCircle) map.removeLayer(radiusCircle);

        marker = L.marker([lat, lon], {
          icon: L.icon({
            iconUrl:
              "https://raw.githubusercontent.com/pointhi/leaflet-color-markers/master/img/marker-icon-" +
              color +
              ".png",
            shadowUrl: "https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.3.4/images/marker-shadow.png",
            iconSize: [25, 41],
            iconAnchor: [12, 41],
            popupAnchor: [1, -34],
            shadowSize: [41, 41],
          }),
        })
          .addTo(map)
          .on("click", () => showLocation(lat, lon))
          .bindPopup(
            "<b>" +
            (data.place_name || lat + ", " + lon) +
            "</b><br>" +
            "Risk: <strong>" +
            data.risk +
            "</strong> (" +
            color +
            " zone)<br>" +
            "Events in radius: " +
            (data.events_count || 0) +
            ", max mag: " +
            (data.max_mag != null ? data.max_mag : "—")
          )
          .openPopup();

        const radiusM = (data.radius_km || params.radius_km || 200) * 1000;
        const stroke =
          color === "red" ? "#e53e3e" : color === "yellow" ? "#d69e2e" : "#38a169";
        radiusCircle = L.circle([lat, lon], {
          radius: radiusM,
          color: stroke,
          fillColor: stroke,
          fillOpacity: 0.08,
          weight: 2,
        }).addTo(map);

        setStatus(
          (data.place_name || lat + ", " + lon) +
          " — " +
          data.risk +
          " risk (green/yellow/red zone). " +
          "Events: " +
          (data.events_count || 0) +
          ", max mag: " +
          (data.max_mag != null ? data.max_mag : "—") +
          (data.model_used ? " [Trained model]" : ""),
          false
        );

        const isModerateOrHigh =
          data.risk_class >= 1 || data.risk === "MEDIUM" || data.risk === "HIGH" || color === "yellow" || color === "red";
        if (isModerateOrHigh && typeof window.showDeviceAlert === "function") {
          const level = data.risk === "HIGH" ? "High" : "Moderate";
          window.showDeviceAlert(
            level +
            " earthquake risk detected for " +
            (data.place_name || (lat + ", " + lon)) +
            ". Tap to focus the map.",
            "danger",
            { requestNotificationPermission: true, title: "Earthquake Alert", scrollToId: "map" }
          );
        }
      })
      .catch((err) => {
        setStatus("Error: " + (err.message || "Could not load data."), true);
        if (marker) marker.bindPopup("Error: " + (err.message || "Failed."));
      });
  }

  function getLocation() {
    if (!navigator.geolocation) {
      setStatus("Geolocation is not supported.", true);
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
      div.onclick = () => {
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
    debounceTimer = setTimeout(() => {
      fetch(cfg.searchUrl + "?q=" + encodeURIComponent(q))
        .then((res) => res.json())
        .then(renderSearchResults)
        .catch(() => {
          searchResults.innerHTML = "<div>Search failed.</div>";
        });
    }, 400);
  });

  myLocBtn.addEventListener("click", getLocation);
  map.on("click", (e) => showLocation(e.latlng.lat, e.latlng.lng));

  // If user is logged in and has a preferred location, use it as the default.
  if (preferred && Number.isFinite(Number(preferred.lat)) && Number.isFinite(Number(preferred.lon))) {
    if (preferred.name) searchBox.value = preferred.name;
    showLocation(Number(preferred.lat), Number(preferred.lon));
  }
})();

