import { useEffect, useRef, useState } from 'react';
import { Link, useSearchParams } from 'react-router-dom';
import api from '../api/axios';
import LoadingSpinner from '../components/LoadingSpinner';
import { useAuth } from '../context/AuthContext';
import { apiError } from '../lib/air';

function VerifyEmail() {
  const [params] = useSearchParams();
  const { token: authToken, user, updateUser } = useAuth();
  const verifyToken = params.get('token') || '';

  const [status, setStatus] = useState(verifyToken ? 'loading' : 'error');
  const [email, setEmail] = useState('');
  const [error, setError] = useState(
    verifyToken ? '' : 'Brak tokenu potwierdzającego w adresie strony.'
  );

  const authRef = useRef({ user, updateUser });
  authRef.current = { user, updateUser };

  useEffect(() => {
    if (!verifyToken) return undefined;
    let cancelled = false;
    setStatus('loading');
    api
      .post('/auth/verify-email', { token: verifyToken })
      .then((res) => {
        if (cancelled) return;
        const verifiedEmail = res.data?.email || '';
        setEmail(verifiedEmail);
        setStatus('ok');
        const activeUser = authRef.current.user;
        if (
          activeUser?.email &&
          verifiedEmail &&
          activeUser.email.toLowerCase() === verifiedEmail.toLowerCase()
        ) {
          authRef.current.updateUser({
            email_verified: true,
            ...(res.data?.is_admin ? { is_admin: true } : {}),
          });
        }
      })
      .catch((err) => {
        if (cancelled) return;
        setError(apiError(err, 'Link potwierdzający jest nieprawidłowy lub wygasł.'));
        setStatus('error');
      });
    return () => {
      cancelled = true;
    };
  }, [verifyToken]);

  return (
    <div className="page page-narrow">
      <div className="page-head">
        <h1>Potwierdzenie adresu e-mail</h1>
      </div>

      {status === 'loading' && <LoadingSpinner text="Sprawdzam link potwierdzający…" />}

      {status === 'ok' && (
        <div className="panel stack">
          <p>
            Adres <strong>{email || 'e-mail'}</strong> został potwierdzony. Możesz już włączyć
            codzienne powiadomienia z prognozą jakości powietrza.
          </p>
          <div>
            <Link to={authToken ? '/profile' : '/login'} className="btn">
              {authToken ? 'Przejdź do profilu' : 'Zaloguj się'}
            </Link>
          </div>
        </div>
      )}

      {status === 'error' && (
        <div className="stack">
          <p className="form-error" role="alert">
            {error}
          </p>
          <div>
            <Link to={authToken ? '/profile' : '/dashboard'} className="btn btn-quiet">
              {authToken ? 'Wróć do profilu' : 'Wróć na stronę główną'}
            </Link>
          </div>
        </div>
      )}
    </div>
  );
}

export default VerifyEmail;
