// Initialize map
var map = L.map('map').setView([20, 77], 5);
L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
    attribution: '&copy; OpenStreetMap contributors'
}).addTo(map);

var marker;
var debounceTimer;

function getLocation() {
    if (navigator.geolocation) {
        navigator.geolocation.getCurrentPosition(
            function (position) {
                showLocation(position.coords.latitude, position.coords.longitude);
            },
            function (err) {
                setStatus('Geolocation error: ' + err.message, true);
            }
        );
    } else {
        setStatus('Geolocation is not supported by this browser.', true);
    }
}

function setStatus(text, isError) {
    var el = document.getElementById('status');
    el.textContent = text;
    el.className = isError ? 'error-msg' : '';
}

function setTableLoading() {
    var tbody = document.querySelector('#forecast-table tbody');
    tbody.innerHTML = '<tr><td colspan="4" class="loading">Loading 5-day forecast…</td></tr>';
    tbody.parentElement.classList.add('empty');
}

function renderForecastTable(data) {
    var tbody = document.querySelector('#forecast-table tbody');
    tbody.parentElement.classList.remove('empty');

    if (!data || !data.forecast || data.forecast.length === 0) {
        tbody.innerHTML = '<tr><td colspan="4">No forecast data available.</td></tr>';
        return;
    }

    tbody.innerHTML = data.forecast.map(function (row) {
        var riskClass = row.flood_risk === 'HIGH' ? 'risk-high' : 'risk-low';
        return (
            '<tr>' +
            '<td>' + row.day + '</td>' +
            '<td>' + row.date + '</td>' +
            '<td>' + row.predicted_rainfall_mm + '</td>' +
            '<td class="risk-cell ' + riskClass + '">' + row.flood_risk + '</td>' +
            '</tr>'
        );
    }).join('');
}

function showLocation(lat, lon) {
    if (marker) map.removeLayer(marker);

    map.setView([lat, lon], 12);
    marker = L.marker([lat, lon])
        .addTo(map)
        .bindPopup('Loading…')
        .openPopup();

    setStatus('Loading 5-day flood forecast…', false);
    setTableLoading();

    fetch('/predict_5day', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ lat: lat, lon: lon })
    })
        .then(function (res) {
            if (!res.ok) {
                return res.json().then(function (err) {
                    throw new Error(err.error || err.detail || 'Request failed');
                });
            }
            return res.json();
        })
        .then(function (data) {
            var iconColor = data.forecast && data.forecast.some(function (d) { return d.flood_risk === 'HIGH'; })
                ? 'red'
                : 'green';
            if (marker) map.removeLayer(marker);
            marker = L.marker([lat, lon], {
                icon: L.icon({
                    iconUrl: 'https://raw.githubusercontent.com/pointhi/leaflet-color-markers/master/img/marker-icon-' + iconColor + '.png',
                    shadowUrl: 'https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.3.4/images/marker-shadow.png',
                    iconSize: [25, 41],
                    iconAnchor: [12, 41],
                    popupAnchor: [1, -34],
                    shadowSize: [41, 41]
                })
            })
                .addTo(map)
                .on('click', function () {
                    showLocation(lat, lon);
                })
                .bindPopup(
                    '<b>' + (data.place_name || lat + ', ' + lon) + '</b><br>5-day forecast loaded.'
                )
                .openPopup();

            setStatus(data.place_name + ' — 5-day forecast loaded.', false);
            renderForecastTable(data);
        })
        .catch(function (err) {
            setStatus('Error: ' + (err.message || 'Could not load forecast.'), true);
            var tbody = document.querySelector('#forecast-table tbody');
            tbody.innerHTML = '<tr><td colspan="4" class="error-msg">' + (err.message || 'Failed to load data.') + '</td></tr>';
            tbody.parentElement.classList.add('empty');
            if (marker) marker.bindPopup('Error: ' + (err.message || 'Failed to load.'));
        });
}

// Search autocomplete
var searchBox = document.getElementById('searchBox');
var searchResults = document.getElementById('searchResults');

searchBox.addEventListener('input', function () {
    clearTimeout(debounceTimer);
    var query = searchBox.value.trim();
    if (query.length < 2) {
        searchResults.innerHTML = '';
        return;
    }

    debounceTimer = setTimeout(function () {
        fetch('/search?q=' + encodeURIComponent(query))
            .then(function (res) { return res.json(); })
            .then(function (data) {
                searchResults.innerHTML = '';
                if (!data || data.length === 0) {
                    searchResults.innerHTML = '<div>No results found</div>';
                    return;
                }
                data.forEach(function (place) {
                    var div = document.createElement('div');
                    div.textContent = place.name;
                    div.onclick = function () {
                        searchResults.innerHTML = '';
                        searchBox.value = place.name;
                        showLocation(place.lat, place.lon);
                    };
                    searchResults.appendChild(div);
                });
            })
            .catch(function () {
                searchResults.innerHTML = '<div>Search failed. Try again.</div>';
            });
    }, 400);
});

// Optional: click on map to set location (if you want)
map.on('click', function (e) {
    showLocation(e.latlng.lat, e.latlng.lng);
});
