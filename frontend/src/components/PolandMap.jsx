import { useEffect, useMemo, useState } from 'react';
import { CircleMarker, GeoJSON, MapContainer, Marker, useMap } from 'react-leaflet';
import L from 'leaflet';
import 'leaflet/dist/leaflet.css';
import api from '../api/axios';
import LoadingSpinner from './LoadingSpinner';
import wojewodztwa from '../assets/wojewodztwa.json';
import { LEVELS, LEVEL_KEYS, apiError, formatApiTime, formatNumber } from '../lib/air';
import '../styles/PolandMap.css';

const POLAND_BOUNDS = L.geoJSON(wojewodztwa).getBounds();

// Strona, po której leży podpis miasta, żeby sąsiednie nie nachodziły na siebie.
const LABEL_SIDE = {
  Szczecin: 'right',
  'Zielona Góra': 'left',
  Poznań: 'top',
  Bydgoszcz: 'top',
  Gdańsk: 'left',
  Olsztyn: 'right',
  Białystok: 'left',
  Warszawa: 'right',
  Łódź: 'left',
  Wrocław: 'left',
  Opole: 'left',
  Katowice: 'left',
  Kraków: 'bottom',
  Kielce: 'right',
  Lublin: 'right',
  Rzeszów: 'right',
};

const escapeHtml = (text) =>
  String(text).replace(/[&<>"']/g, (c) => ({
    '&': '&amp;',
    '<': '&lt;',
    '>': '&gt;',
    '"': '&quot;',
    "'": '&#39;',
  })[c]);

const val = (v) => (v == null ? '-' : formatNumber(v, 0));

// Znacznik miasta wojewódzkiego: kropka, nazwa i wartości pyłów obok niej.
function cityIcon(region, active) {
  const level = region.level?.key ?? 'none';
  const side = LABEL_SIDE[region.city] ?? 'right';
  const html =
    `<span class="cm-dot"></span>` +
    `<span class="cm-label">` +
    `<b class="cm-name">${escapeHtml(region.city)}</b>` +
    `<span class="cm-vals"><span>PM2.5 <em>${val(region.pm2_5)}</em></span>` +
    `<span>PM10 <em>${val(region.pm10)}</em></span></span>` +
    `<span class="cm-more">` +
    `<span>NO₂ <em>${val(region.no2)}</em></span>` +
    `<span>O₃ <em>${val(region.o3)}</em></span>` +
    `<span>AQI <em>${val(region.aqi)}</em></span>` +
    `</span></span>`;
  return L.divIcon({
    className: `city-marker side-${side} level-${level}${active ? ' is-active' : ''}`,
    html,
    iconSize: [0, 0],
  });
}

// Dopasowuje widok do granic Polski i przelicza go po zmianie rozmiaru kontenera.
function FitPoland() {
  const map = useMap();
  useEffect(() => {
    const fit = () => {
      map.invalidateSize();
      map.fitBounds(POLAND_BOUNDS, { padding: [62, 4], animate: false });
    };
    fit();
    const observer = new ResizeObserver(fit);
    observer.observe(map.getContainer());
    return () => observer.disconnect();
  }, [map]);
  return null;
}

// Mapa Polski: każde województwo jest zabarwione poziomem PM2.5 w jego mieście wojewódzkim.
function PolandMap({ location, onSelectCity }) {
  const [data, setData] = useState(null);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(true);
  const [reloadKey, setReloadKey] = useState(0);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError('');
    api
      .get('/air/regions')
      .then((res) => {
        if (!cancelled) setData(res.data);
      })
      .catch((err) => {
        if (cancelled) return;
        setData(null);
        setError(apiError(err, 'Nie udało się pobrać danych dla województw.'));
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [reloadKey]);

  const byName = useMemo(
    () => Object.fromEntries((data?.regions ?? []).map((region) => [region.name, region])),
    [data]
  );

  const styleFeature = (feature) => {
    const region = byName[feature.properties.nazwa];
    return {
      className: `region region-${region?.level?.key ?? 'none'}`,
      weight: 1.4,
      fillOpacity: 0.88,
    };
  };

  const onEachFeature = (feature, layer) => {
    const region = byName[feature.properties.nazwa];
    if (!region) return;
    const src = region.measured ? 'GIOŚ' : 'CAMS';
    const value =
      region.pm2_5 != null
        ? `${formatNumber(region.pm2_5)} µg/m³, ${escapeHtml(region.level.label)} (${src})`
        : 'brak odczytu';
    layer.bindTooltip(
      `<strong>${escapeHtml(feature.properties.nazwa)}</strong><br/>${escapeHtml(region.city)}: ${value}`,
      { sticky: true, className: 'region-tip' }
    );
    layer.on('click', () =>
      onSelectCity({
        name: region.city,
        latitude: region.latitude,
        longitude: region.longitude,
      })
    );
  };

  // Klucz wymusza przerysowanie warstwy po nadejściu nowych odczytów.
  const layerKey = (data?.regions ?? [])
    .map((r) => `${r.level?.key ?? '-'}:${r.pm2_5 ?? '-'}`)
    .join('|');

  return (
    <aside className="poland-map" aria-labelledby="poland-map-title">
      <h2 id="poland-map-title">Polska według województw</h2>
      <div className="poland-map-frame">
        <MapContainer
          center={[52.1, 19.4]}
          zoom={6}
          zoomControl={false}
          dragging={false}
          touchZoom={false}
          doubleClickZoom={false}
          scrollWheelZoom={false}
          boxZoom={false}
          keyboard={false}
          attributionControl={false}
          zoomSnap={0}
        >
          <FitPoland />
          <GeoJSON
            key={layerKey || 'empty'}
            data={wojewodztwa}
            style={styleFeature}
            onEachFeature={onEachFeature}
          />
          {location && (
            <CircleMarker
              key={`pin-${layerKey}-${location.latitude}-${location.longitude}`}
              center={[location.latitude, location.longitude]}
              radius={9}
              className="map-pin"
              interactive={false}
            />
          )}
          {(data?.regions ?? []).map((region) => (
            <Marker
              key={`${region.city}-${region.pm2_5}-${region.pm10}-${location?.name === region.city}`}
              position={[region.latitude, region.longitude]}
              icon={cityIcon(region, location?.name === region.city)}
              title={`${region.city} (${region.measured ? 'GIOŚ' : 'CAMS'}): PM2.5 ${val(region.pm2_5)} µg/m³, PM10 ${val(region.pm10)} µg/m³, NO₂ ${val(region.no2)} µg/m³, O₃ ${val(region.o3)} µg/m³, AQI ${val(region.aqi)}`}
              zIndexOffset={location?.name === region.city ? 500 : 0}
              eventHandlers={{
                click: () =>
                  onSelectCity({
                    name: region.city,
                    latitude: region.latitude,
                    longitude: region.longitude,
                  }),
              }}
            />
          ))}
        </MapContainer>
        {loading && !data && (
          <div className="poland-map-overlay">
            <LoadingSpinner text="Pobieram dane…" />
          </div>
        )}
      </div>

      {error && !loading && (
        <div className="notice" role="alert">
          <p>{error}</p>
          <button
            type="button"
            className="btn btn-quiet btn-small"
            onClick={() => setReloadKey((k) => k + 1)}
          >
            Spróbuj ponownie
          </button>
        </div>
      )}

      <ul className="poland-legend">
        {LEVEL_KEYS.map((key) => (
          <li key={key} data-level={key}>
            <span className="swatch" aria-hidden="true" />
            {LEVELS[key].label}
          </li>
        ))}
        <li>
          <span className="swatch swatch-pin" aria-hidden="true" />
          Twoja lokalizacja
        </li>
      </ul>

      {data?.source && (
        <p className="map-source">
          {data.time ? `${formatApiTime(data.time)} · ` : ''}Źródło: {data.source} (µg/m³).
        </p>
      )}

      {data && (
        <ul className="visually-hidden">
          {data.regions.map((region) => (
            <li key={region.name}>
              {region.name}, {region.city}:{' '}
              {region.pm2_5 != null
                ? `${formatNumber(region.pm2_5)} µg/m³, ${region.level.label}`
                : 'brak odczytu'}
            </li>
          ))}
        </ul>
      )}
    </aside>
  );
}

export default PolandMap;
