import React, { useState, useEffect } from 'react';
import { useAuth } from '../../context/AuthContext';
import api from '../../api/client';
import { Package, Clock } from 'lucide-react';

export const AccountPage: React.FC = () => {
  const { user, login, logout } = useAuth();
  const [isLoginTab, setIsLoginTab] = useState(true);
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [fullName, setFullName] = useState('');
  const [orders, setOrders] = useState<any[]>([]);

  useEffect(() => {
    if (user) {
      api.get('/orders').then((res) => setOrders(res.data)).catch(console.error);
    }
  }, [user]);

  const handleAuthSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    try {
      if (isLoginTab) {
        const res = await api.post('/auth/login', { email, password });
        login(res.data.access_token, res.data.user);
      } else {
        const res = await api.post('/auth/register', { email, password, full_name: fullName });
        login(res.data.access_token, res.data.user);
      }
    } catch (err: any) {
      alert(err.response?.data?.detail || 'Thao tác thất bại.');
    }
  };

  if (!user) {
    return (
      <div className="max-w-md mx-auto px-4 py-16">
        <div className="bg-white p-8 rounded-3xl border border-gray-100 shadow-sm space-y-6">
          <div className="flex border-b border-gray-100">
            <button
              onClick={() => setIsLoginTab(true)}
              className={`flex-1 pb-3 text-sm font-bold transition-colors ${
                isLoginTab ? 'text-orange-600 border-b-2 border-orange-600' : 'text-gray-400'
              }`}
            >
              Đăng nhập
            </button>
            <button
              onClick={() => setIsLoginTab(false)}
              className={`flex-1 pb-3 text-sm font-bold transition-colors ${
                !isLoginTab ? 'text-orange-600 border-b-2 border-orange-600' : 'text-gray-400'
              }`}
            >
              Đăng ký
            </button>
          </div>

          <form onSubmit={handleAuthSubmit} className="space-y-4 text-xs">
            {!isLoginTab && (
              <div>
                <label className="text-gray-600 block mb-1">Họ và tên *</label>
                <input
                  type="text"
                  required
                  value={fullName}
                  onChange={(e) => setFullName(e.target.value)}
                  className="w-full p-2.5 border border-gray-200 rounded-xl focus:outline-none focus:border-orange-500"
                />
              </div>
            )}
            <div>
              <label className="text-gray-600 block mb-1">Email *</label>
              <input
                type="email"
                required
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                placeholder="vidu@gmail.com"
                className="w-full p-2.5 border border-gray-200 rounded-xl focus:outline-none focus:border-orange-500"
              />
            </div>
            <div>
              <label className="text-gray-600 block mb-1">Mật khẩu *</label>
              <input
                type="password"
                required
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                className="w-full p-2.5 border border-gray-200 rounded-xl focus:outline-none focus:border-orange-500"
              />
            </div>

            <button
              type="submit"
              className="w-full bg-orange-600 hover:bg-orange-700 text-white font-bold py-3 rounded-xl shadow-md shadow-orange-600/20 text-sm transition-all"
            >
              {isLoginTab ? 'Đăng nhập ngay' : 'Tạo tài khoản'}
            </button>
          </form>

          <div className="pt-4 border-t border-gray-100 text-[11px] text-gray-500 text-center">
            Tài khoản demo:<br />
            Admin: <span className="font-semibold text-gray-700">admin@smartfood.vn / Admin@123456</span><br />
            Khách: <span className="font-semibold text-gray-700">khachhang@smartfood.vn / Khach@123456</span>
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="max-w-4xl mx-auto px-4 py-8 space-y-8">
      <div className="bg-white p-6 rounded-3xl border border-gray-100 shadow-sm flex items-center justify-between">
        <div>
          <h2 className="text-xl font-bold text-gray-900">{user.full_name}</h2>
          <p className="text-xs text-gray-500">{user.email} • {user.role === 'ADMIN' ? 'Quản trị viên' : 'Khách hàng thành viên'}</p>
        </div>
        <button onClick={logout} className="text-xs text-red-600 border border-red-200 px-3 py-1.5 rounded-xl hover:bg-red-50">
          Đăng xuất
        </button>
      </div>

      <div className="space-y-4">
        <h3 className="text-lg font-bold text-gray-900 flex items-center gap-2">
          <Package className="w-5 h-5 text-orange-600" /> Lịch sử đơn hàng của bạn
        </h3>

        {orders.length === 0 ? (
          <div className="bg-white rounded-2xl p-8 text-center text-gray-400 text-sm border border-gray-100">
            Bạn chưa có đơn hàng nào. Hãy đặt thử một món ngon nhé!
          </div>
        ) : (
          <div className="space-y-4">
            {orders.map((o) => (
              <div key={o.id} className="bg-white p-5 rounded-2xl border border-gray-100 shadow-xs space-y-3">
                <div className="flex justify-between items-center text-xs">
                  <span className="font-bold text-gray-900">Mã đơn #{o.order_code}</span>
                  <span className="bg-amber-100 text-amber-700 font-bold px-2.5 py-0.5 rounded-full">{o.status}</span>
                </div>
                <div className="text-xs text-gray-500 space-y-1">
                  {o.items.map((it: any, idx: number) => (
                    <div key={idx} className="flex justify-between">
                      <span>{it.quantity}x {it.food_name}</span>
                      <span>{it.subtotal.toLocaleString('vi-VN')} đ</span>
                    </div>
                  ))}
                </div>
                <div className="pt-2 border-t border-gray-100 flex justify-between items-center text-sm font-bold text-gray-900">
                  <span>Tổng cộng:</span>
                  <span className="text-orange-600">{o.total_amount.toLocaleString('vi-VN')} đ</span>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
};

