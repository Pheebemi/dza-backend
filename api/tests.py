from unittest.mock import patch

from django.contrib.auth.models import User
from rest_framework.authtoken.models import Token
from rest_framework.test import APITestCase

from .models import Message


class ChatErrorTests(APITestCase):
    def setUp(self):
        user = User.objects.create_user('ada', password='secret12')
        token = Token.objects.create(user=user)
        self.client.credentials(HTTP_AUTHORIZATION=f'Token {token.key}')

    def ask(self, error=None, reply='Səko!'):
        with patch('api.views.get_gemini_response', side_effect=error, return_value=reply):
            return self.client.post('/api/chat/', {'message': 'hello'}, format='json')

    def test_failure_hides_server_details(self):
        with self.assertLogs('api.views', level='ERROR') as logs:
            res = self.ask(RuntimeError('bad key sk-123 in /home/jenjo/app.py'))
        self.assertEqual(res.status_code, 500)
        self.assertEqual(set(res.data), {'error'})
        for leak in ('sk-123', '/home/', 'Traceback', 'RuntimeError'):
            self.assertNotIn(leak, res.content.decode())
        # The details still reach the server log.
        self.assertIn('sk-123', '\n'.join(logs.output))

    def test_failure_saves_nothing(self):
        with self.assertLogs('api.views', level='ERROR'):
            self.ask(RuntimeError('boom'))
        self.assertEqual(Message.objects.count(), 0)

    def test_rate_limit_asks_to_wait(self):
        with self.assertLogs('api.views', level='WARNING'):
            res = self.ask(RuntimeError('429 RESOURCE_EXHAUSTED for org_secret'))
        self.assertEqual(res.status_code, 429)
        self.assertNotIn('org_secret', res.content.decode())

    def test_reply_is_saved(self):
        res = self.ask()
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.data['reply'], 'Səko!')
        self.assertEqual(Message.objects.count(), 2)


class LoginTests(APITestCase):
    def test_unknown_token_is_rejected(self):
        # The web app relies on 401 to send people back to the login page.
        self.client.credentials(HTTP_AUTHORIZATION='Token nope')
        self.assertEqual(self.client.get('/api/conversations/').status_code, 401)

    def test_logging_in_again_keeps_other_devices_signed_in(self):
        User.objects.create_user('ada', password='secret12')
        login = lambda: self.client.post(  # noqa: E731
            '/api/auth/login/', {'username': 'ada', 'password': 'secret12'}, format='json'
        ).data['token']
        self.assertEqual(login(), login())
