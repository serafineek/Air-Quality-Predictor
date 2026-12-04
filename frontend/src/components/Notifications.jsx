import { useEffect, useState } from 'react';
import { toast } from 'react-toastify';
import api from '../api/axios';
import { useAuth } from '../context/AuthContext';
import { apiError } from '../lib/air';
import '../styles/Notifications.css';

// Ustawienia codziennego e-maila z prognozą dla ulubionego miasta.
function Notifications() {
  const { user } = useAuth();
  const [state, setState] = useState(null);
  const [busy, setBusy] = useState(false);
  const [preview, setPreview] = useState(null);
  const [previewError, setPreviewError] = useState('');

  const load = () =>
    api
      .get('/user/notifications')
      .then((res) => setState(res.data))
      .catch(() => setState(null));

  // Zmiana miasta w profilu zmienia też to, czego dotyczy e-mail.
  useEffect(() => {
    load();
    setPreview(null);
  }, [user?.city]);

  const save = async (patch) => {
    setBusy(true);
    try {
      const { data } = await api.put('/user/notifications', {
        enabled: state.enabled,
        period: state.period,
        ...patch,
      });
      setState(data);
      setPreview(null);
      if (patch.enabled === true) toast.success('Powiadomienia włączone.');
      if (patch.enabled === false) toast.info('Powiadomienia wyłączone.');
    } catch (err) {
      toast.error(apiError(err, 'Nie udało się zapisać ustawień.'));
    } finally {
      setBusy(false);
    }
  };

  const showPreview = async () => {
    setBusy(true);
    setPreviewError('');
    try {
      const { data } = await api.get('/user/notifications/preview', { timeout: 60000 });
      setPreview(data);
    } catch (err) {
      setPreview(null);
      setPreviewError(apiError(err, 'Nie udało się przygotować podglądu.'));
    } finally {
      setBusy(false);
    }
  };

  const sendTest = async () => {
    setBusy(true);
    try {
      await api.post('/user/notifications/test', null, { timeout: 60000 });
      toast.success(`Wysłano wiadomość na ${state.email}.`);
    } catch (err) {
      toast.error(apiError(err, 'Nie udało się wysłać wiadomości.'));
    } finally {
      setBusy(false);
    }
  };

  if (!state) return null;

  const hour = state.period === 'morning' ? state.morning_hour : state.evening_hour;

  return (
    <section className="notify" aria-labelledby="notify-title">
      <h2 id="notify-title">Powiadomienia e-mail</h2>
      <p className="notify-lede">
        Codziennie dostaniesz na {state.email} prognozę dla ulubionego miasta i krótką poradę, np.
        kiedy lepiej zostać w domu albo założyć maseczkę.
      </p>

      {!state.has_city && (
        <p className="notify-warn">Najpierw zapisz ulubione miasto w sekcji obok.</p>
      )}

      <div className="notify-controls">
        <label className="notify-switch">
          <input
            type="checkbox"
            checked={state.enabled}
            disabled={busy || (!state.has_city && !state.enabled)}
            onChange={(e) => save({ enabled: e.target.checked })}
          />
          <span>Wysyłaj codzienną prognozę{state.city ? ` dla miasta ${state.city}` : ''}</span>
        </label>

        <fieldset className="notify-period" disabled={busy}>
          <legend className="visually-hidden">Pora wysyłki</legend>
          <label>
            <input
              type="radio"
              name="period"
              checked={state.period === 'morning'}
              onChange={() => save({ period: 'morning' })}
            />
            Rano ({state.morning_hour}:00), pogoda na dziś
          </label>
          <label>
            <input
              type="radio"
              name="period"
              checked={state.period === 'evening'}
              onChange={() => save({ period: 'evening' })}
            />
            Wieczorem ({state.evening_hour}:00), pogoda na jutro
          </label>
        </fieldset>
      </div>

      <div className="notify-actions">
        <button type="button" className="btn btn-quiet btn-small" onClick={showPreview} disabled={busy || !state.has_city}>
          Zobacz podgląd
        </button>
        <button
          type="button"
          className="btn btn-quiet btn-small"
          onClick={sendTest}
          disabled={busy || !state.has_city || !state.smtp_configured || !state.sending_active}
        >
          Wyślij teraz
        </button>
      </div>

      {!state.smtp_configured && (
        <p className="notify-hint">
          Serwer pocztowy nie jest jeszcze skonfigurowany, więc wiadomości nie zostaną wysłane.
          Podgląd działa. Jak to ustawić, opisuje README (zmienne SMTP_*).
        </p>
      )}
      {state.enabled && state.smtp_configured && (
        <p className="notify-hint">Następna wiadomość przyjdzie około godziny {hour}:00.</p>
      )}

      {previewError && (
        <p className="form-error" role="alert">
          {previewError}
        </p>
      )}

      {preview && (
        <article className="mail-preview" aria-label="Podgląd wiadomości">
          <p className="mail-subject">{preview.subject}</p>
          {preview.html ? (
            <div
              className="mail-preview-html"
              dangerouslySetInnerHTML={{ __html: preview.html }}
            />
          ) : (
            <pre>{preview.text}</pre>
          )}
        </article>
      )}
    </section>
  );
}

export default Notifications;
