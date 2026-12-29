import { useEffect, useMemo, useRef } from 'react';
import { MapContainer, TileLayer, Marker, Popup, useMap, useMapEvents } from 'react-leaflet';
import L from 'leaflet';
import 'leaflet/dist/leaflet.css';
import markerIcon from 'leaflet/dist/images/marker-icon.png';
import markerIcon2x from 'leaflet/dist/images/marker-icon-2x.png';
import markerShadow from 'leaflet/dist/images/marker-shadow.png';
import '../styles/CityMap.css';

// Vite nie rozwiązuje domyślnych ścieżek ikon Leaflet - ustawiamy je ręcznie.
delete L.Icon.Default.prototype._getIconUrl;
L.Icon.Default.mergeOptions({
  iconUrl: markerIcon,
  iconRetinaUrl: markerIcon2x,
  shadowUrl: markerShadow,
});

const POLAND_CENTER = [52.0, 19.4];
const POLAND_ZOOM = 6;
const CITY_ZOOM = 11;

// Klik w mapę ustawia dokładny punkt.
function ClickHandler({ onPick }) {
  useMapEvents({
    click(e) {
      const { lat, lng } = e.latlng.wrap();
      onPick(lat, lng);
    },
  });
  return null;
}

// Płynnie przelatuje do nowej lokalizacji (np. po wyborze miasta z wyszukiwarki).
// Przy kliknięciu / przeciągnięciu na mapie (enabled = false) widok zostaje bez zmian.
function FlyToCity({ latitude, longitude, enabled }) {
  const map = useMap();
  const enabledRef = useRef(enabled);
  enabledRef.current = enabled;

  useEffect(() => {
    if (latitude == null || longitude == null || !enabledRef.current) return;
    map.flyTo([latitude, longitude], CITY_ZOOM, { duration: 1.2 });
  }, [map, latitude, longitude]);

  return null;
}

function CityMap({ name, latitude, longitude, flyOnChange = true, onPick }) {
  const lat = latitude == null ? NaN : Number(latitude);
  const lon = longitude == null ? NaN : Number(longitude);
  const hasPoint = Number.isFinite(lat) && Number.isFinite(lon);

  const markerRef = useRef(null);
  const markerEvents = useMemo(
    () => ({
      dragend() {
        const marker = markerRef.current;
        if (!marker || !onPick) return;
        const { lat: newLat, lng: newLng } = marker.getLatLng().wrap();
        onPick(newLat, newLng);
      },
    }),
    [onPick]
  );

  return (
    <div className="city-map-block">
      <div className="city-map-wrapper">
        <MapContainer
          center={hasPoint ? [lat, lon] : POLAND_CENTER}
          zoom={hasPoint ? CITY_ZOOM : POLAND_ZOOM}
          scrollWheelZoom={false}
          className="city-map"
        >
          <TileLayer
            attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>'
            url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
          />
          {onPick && <ClickHandler onPick={onPick} />}
          {hasPoint && (
            <>
              <Marker
                position={[lat, lon]}
                draggable={Boolean(onPick)}
                ref={markerRef}
                eventHandlers={markerEvents}
              >
                <Popup>
                  <strong>{name}</strong>
                  <br />
                  {lat.toFixed(5)}°, {lon.toFixed(5)}°
                </Popup>
              </Marker>
              <FlyToCity latitude={lat} longitude={lon} enabled={flyOnChange} />
            </>
          )}
        </MapContainer>
      </div>
      {onPick && (
        <p className="city-map-hint">
          Kliknij na mapie lub przeciągnij znacznik, aby ustawić dokładną lokalizację pomiaru.
        </p>
      )}
    </div>
  );
}

export default CityMap;
