import { useEffect, useRef, useState } from 'react';
import { useLocation, useNavigate } from 'react-router-dom';
import { toast } from 'react-toastify';
import { useAuth } from '../context/AuthContext';
import CitySearch from '../components/CitySearch';
import CityMap from '../components/CityMap';
import PasswordForm from '../components/PasswordForm';
import AdminMail from '../components/AdminMail';
import Notifications from '../components/Notifications';
import api from '../api/axios';
import { apiError, formatCoord } from '../lib/air';
import '../styles/Profile.css';

function Profile() {
  const { user, updateUser, logout } = useAuth();
  const navigate = useNavigate();
  const [selectedCity, setSelectedCity] = useState(null);
  const [saving, setSaving] = useState(false);
  const [deletePassword, setDeletePassword] = useState('');
  const [deleting, setDeleting] = useState(false);
  const reverseRequestId = useRef(0);
  const { hash } = useLocation();

  // Link z menu (/profile#haslo) przewija do formularza zmiany hasła (również po załadowaniu paneli nad nim).
  useEffect(() => {
    if (!hash) return undefined;
    const id = hash.slice(1);
    const scroll = () => document.getElementById(id)?.scrollIntoView({ behavior: 'smooth' });
    scroll();
    const layout = document.querySelector('.profile-layout');
    if (!layout || typeof ResizeObserver === 'undefined') return undefined;
    const observer = new ResizeObserver(scroll);
    observer.observe(layout);
    const stop = window.setTimeout(() => observer.disconnect(), 1500);
    return () => {
      window.clearTimeout(stop);
      observer.disconnect();
    };
  }, [hash]);

  useEffect(() => {
    if (user?.city) {
      setSelectedCity({
        name: user.city,
        latitude: user.city_latitude,
        longitude: user.city_longitude,
        source: 'saved',
      });
    } else {
      setSelectedCity(null);
    }
  }, [user?.city, user?.city_latitude, user?.city_longitude]);

  const handleCitySelect = (city) => {
    reverseRequestId.current += 1; // unieważnia ewentualne trwające zapytanie o nazwę punktu
    setSelectedCity({ ...city, source: 'search' });
  };

  // Dokładny punkt wskazany na mapie (klik lub przeciągnięcie znacznika).
  const handleMapPick = async (rawLat, rawLon) => {
    const latitude = Number(rawLat.toFixed(5));
    const longitude = Number(rawLon.toFixed(5));
    const requestId = ++reverseRequestId.current;

    // Najpierw ustawiamy punkt z nazwą zastępczą, żeby znacznik reagował od razu.
    setSelectedCity({
      name: `Punkt ${latitude.toFixed(4)}°, ${longitude.toFixed(4)}°`,
      latitude,
      longitude,
      source: 'map',
    });

    try {
      const response = await api.get('/geo/reverse', {
        params: { lat: latitude, lon: longitude },
      });
      if (requestId !== reverseRequestId.current) return; // użytkownik wskazał już inny punkt
      const placeName = response.data?.name;
      if (placeName) {
        setSelectedCity((prev) => (prev ? { ...prev, name: placeName } : prev));
      }
    } catch (err) {
      console.error('Nie udało się ustalić nazwy miejscowości dla punktu:', err);
    }
  };

  const handleSaveProfile = async (e) => {
    e.preventDefault();
    setSaving(true);
    try {
      const response = await api.put('/user/profile', {
        city: selectedCity?.name || null,
        city_latitude: selectedCity?.latitude ?? null,
        city_longitude: selectedCity?.longitude ?? null,
      });
      updateUser(response.data);
      toast.success('Zapisano domyślną miejscowość.');
    } catch (err) {
      console.error(err);
      toast.error('Nie udało się zapisać zmian.');
    } finally {
      setSaving(false);
    }
  };

  const handleClearCity = async () => {
    setSaving(true);
    try {
      const response = await api.put('/user/profile', {
        city: null,
        city_latitude: null,
        city_longitude: null,
      });
      updateUser(response.data);
      setSelectedCity(null);
      toast.info('Usunięto domyślną miejscowość.');
    } catch (err) {
      console.error(err);
      toast.error('Nie udało się usunąć miejscowości.');
    } finally {
      setSaving(false);
    }
  };

  const handleDeleteAccount = async (e) => {
    e.preventDefault();
    if (!deletePassword) return;
    setDeleting(true);
    try {
      await api.delete('/user/account', { data: { password: deletePassword } });
      logout();
      toast.info('Konto zostało usunięte.');
      navigate('/dashboard', { replace: true });
    } catch (err) {
      toast.error(apiError(err, 'Nie udało się usunąć konta.'));
    } finally {
      setDeleting(false);
    }
  };

  const joined = user?.created_at
    ? new Date(user.created_at).toLocaleDateString('pl-PL', {
        year: 'numeric',
        month: 'long',
        day: 'numeric',
      })
    : 'Brak danych';

  return (
    <div className="page">
      <div className="page-head">
        <h1>Profil</h1>
      </div>

      <div className="profile-layout">
        <section>
          <h2>Konto</h2>
          <dl className="ledger profile-ledger">
            <div className="ledger-row">
              <dt>Nazwa użytkownika</dt>
              <dd>{user?.username || '-'}</dd>
            </div>
            <div className="ledger-row">
              <dt>Adres e-mail</dt>
              <dd>{user?.email || '-'}</dd>
            </div>
            <div className="ledger-row">
              <dt>Rola</dt>
              <dd>{user?.is_admin ? 'Administrator' : 'Użytkownik'}</dd>
            </div>
            <div className="ledger-row">
              <dt>Data dołączenia</dt>
              <dd>{joined}</dd>
            </div>
          </dl>

          <Notifications />
          {user?.is_admin && <AdminMail />}

          <h2 id="haslo" className="password-title">
            Zmiana hasła
          </h2>
          <PasswordForm />

          <details className="account-delete">
            <summary>Usuń konto</summary>
            <form onSubmit={handleDeleteAccount} className="account-delete-form">
              <p className="muted">
                Konto, zapisana miejscowość i ustawienia powiadomień zostaną trwale usunięte.
              </p>
              <div className="field">
                <label htmlFor="delete-password">Potwierdź hasłem</label>
                <input
                  id="delete-password"
                  type="password"
                  value={deletePassword}
                  onChange={(e) => setDeletePassword(e.target.value)}
                  autoComplete="current-password"
                  required
                  disabled={deleting}
                />
              </div>
              <button
                type="submit"
                className="btn btn-danger btn-small"
                disabled={deleting || !deletePassword}
              >
                {deleting ? 'Usuwanie…' : 'Usuń konto na stałe'}
              </button>
            </form>
          </details>
        </section>

        <section className="panel">
          <h2>Domyślna miejscowość</h2>
          <form onSubmit={handleSaveProfile} className="stack">
            <div className="field">
              <span className="field-label">Wyszukaj miejscowość</span>
              <CitySearch
                onSelectCity={handleCitySelect}
                placeholder={
                  user?.city ? `Zmień miejscowość (teraz: ${user.city})` : 'Np. Wrocław, Kraków'
                }
              />
            </div>

            <CityMap
              name={selectedCity?.name}
              latitude={selectedCity?.latitude}
              longitude={selectedCity?.longitude}
              flyOnChange={selectedCity?.source !== 'map'}
              onPick={handleMapPick}
            />

            {selectedCity ? (
              <p className="selected-line">
                <strong>{selectedCity.name}</strong>
                {selectedCity.latitude != null && selectedCity.longitude != null && (
                  <span className="muted num">
                    {' '}
                    {formatCoord(selectedCity.latitude, selectedCity.longitude)}
                  </span>
                )}
              </p>
            ) : (
              <p className="muted">
                Nie wybrano jeszcze miejscowości. Wyszukaj ją powyżej albo kliknij punkt na mapie.
              </p>
            )}

            <div className="profile-actions">
              <button type="submit" className="btn" disabled={saving || !selectedCity}>
                {saving ? 'Zapisywanie…' : 'Zapisz miejscowość'}
              </button>
              {user?.city && (
                <button
                  type="button"
                  className="link-btn"
                  onClick={handleClearCity}
                  disabled={saving}
                >
                  Usuń domyślną miejscowość
                </button>
              )}
            </div>
          </form>
        </section>
      </div>
    </div>
  );
}

export default Profile;
