import { useEffect, useState } from 'react';
import { toast } from 'react-toastify';
import api from '../api/axios';
import { apiError } from '../lib/air';
import '../styles/Notifications.css';

function AdminMail() {
  const [state, setState] = useState(null);
  const [busy, setBusy] = useState(false);

  const load = () => {
    api
      .get('/admin/mail')
      .then((res) => setState(res.data))
      .catch(() => setState(null));
  };

  useEffect(() => {
    load();
  }, []);

  const toggle = async (enabled) => {
    setBusy(true);
    try {
      const { data } = await api.put('/admin/mail', { sending_enabled: enabled });
      setState(data);
      toast.success(enabled ? 'Wysyłka alertów włączona.' : 'Wysyłka alertów wyłączona.');
    } catch (err) {
      toast.error(apiError(err, 'Nie udało się zapisać ustawienia.'));
    } finally {
      setBusy(false);
    }
  };

  if (!state) return null;

  return (
    <section className="panel notify" aria-labelledby="admin-mail-title">
      <h2 id="admin-mail-title">Wysyłka alertów (administrator)</h2>
      <p className="notify-lede">
        SMTP konfigurujesz w zmiennych środowiskowych kontenera backendu. Tutaj włączasz lub
        wyłączasz faktyczną wysyłkę — domyślnie jest wyłączona.
      </p>
      <dl className="retrain-grid">
        <div>
          <dt>SMTP w ENV</dt>
          <dd>{state.smtp_configured ? 'skonfigurowane' : 'brak (SMTP_HOST, SMTP_FROM)'}</dd>
        </div>
        <div>
          <dt>NOTIFY_SEND_ENABLED</dt>
          <dd>{state.env_send_enabled ? 'tak' : 'nie'}</dd>
        </div>
        <div>
          <dt>Wysyłka aktywna</dt>
          <dd>{state.sending_active ? 'tak' : 'nie'}</dd>
        </div>
      </dl>
      <div className="notify-actions">
        <button
          type="button"
          className="btn btn-small"
          disabled={busy || !state.smtp_configured}
          onClick={() => toggle(!state.admin_sending_enabled)}
        >
          {state.admin_sending_enabled ? 'Wyłącz wysyłkę' : 'Włącz wysyłkę'}
        </button>
      </div>
      <p className="notify-hint">
        Instrukcja podłączenia poczty: docs/powiadomienia-email-smtp.md w repozytorium / sklepie
        agenta.
      </p>
    </section>
  );
}

export default AdminMail;