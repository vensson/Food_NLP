import React, { useState } from 'react';
import { useAuth } from '../../context/AuthContext';
import { Trash2, ShoppingBag, ArrowRight } from 'lucide-react';
import { Link, useNavigate } from 'react-router-dom';
import api from '../../api/client';

export const CartPage: React.FC = () => {
  const { cart, removeFromCart, refreshCart, user } = useAuth();
  const navigate = useNavigate();
  const [recipientName, setRecipientName] = useState(user?.full_name || '');
  const [recipientPhone, setRecipientPhone] = useState(user?.phone || '0987654321');
  const [deliveryAddress, setDeliveryAddress] = useState(user?.address || '268 Lý Thường Kiệt, Q10, TP.HCM');
  const [note, setNote] = useState('');
  const [loading, setLoading] = useState(false);

  const handleCheckout = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!recipientName || !recipientPhone || !deliveryAddress) {
      alert('Vui lòng điền đầy đủ thông tin giao hàng.');
      return;
    }
    setLoading(true);
    try {
      const res = await api.post('/orders', {
        recipient_name: recipientName,
        recipient_phone: recipientPhone,
        delivery_address: deliveryAddress,
        note,
        payment_method: 'COD'
      });
      alert(`Đặt hàng thành công! Mã đơn: #${res.data.order_code}`);
      refreshCart();
      navigate('/account');
    } catch (err: any) {
      alert(err.response?.data?.detail || 'Không thể tạo đơn hàng.');
    } finally {
      setLoading(false);
    }
  };

  if (cart.items.length === 0) {
    return (
      <div className="max-w-xl mx-auto px-4 py-20 text-center space-y-4">
        <div className="w-16 h-16 bg-orange-100 text-orange-600 rounded-full flex items-center justify-center mx-auto">
          <ShoppingBag className="w-8 h-8" />
        </div>
        <h2 className="text-xl font-bold text-gray-900">Giỏ hàng của bạn đang trống</h2>
        <p className="text-sm text-gray-500">Hãy thêm món ăn bạn yêu thích vào giỏ hàng hoặc nhờ AI Chatbot gợi ý nhé!</p>
        <Link to="/menu" className="inline-flex items-center gap-2 bg-orange-600 text-white font-semibold px-6 py-3 rounded-xl shadow-sm hover:bg-orange-700 transition-colors">
          Xem thực đơn <ArrowRight className="w-4 h-4" />
        </Link>
      </div>
    );
  }

  const shippingFee = cart.total_amount >= 150000 ? 0 : 15000;
  const finalTotal = cart.total_amount + shippingFee;

  return (
    <div className="max-w-6xl mx-auto px-4 py-8">
      <h1 className="text-2xl font-bold text-gray-900 mb-8">Giỏ hàng & Thanh toán</h1>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-8">
        {/* Cart Items List */}
        <div className="lg:col-span-2 space-y-4">
          <div className="bg-white rounded-2xl border border-gray-100 p-6 shadow-sm divide-y divide-gray-100">
            {cart.items.map((item) => (
              <div key={item.id} className="py-4 first:pt-0 last:pb-0 flex items-center justify-between gap-4">
                <img src={item.image_url} alt={item.name} className="w-16 h-16 rounded-xl object-cover bg-gray-100" />
                <div className="flex-1">
                  <h4 className="font-bold text-gray-900 text-sm">{item.name}</h4>
                  <span className="text-xs text-gray-500">{item.unit_price.toLocaleString('vi-VN')} đ × {item.quantity}</span>
                </div>
                <div className="text-sm font-bold text-gray-900">
                  {item.subtotal.toLocaleString('vi-VN')} đ
                </div>
                <button onClick={() => removeFromCart(item.food_id)} className="p-2 text-gray-400 hover:text-red-600">
                  <Trash2 className="w-4 h-4" />
                </button>
              </div>
            ))}
          </div>
        </div>

        {/* Checkout Form */}
        <div className="bg-white rounded-2xl border border-gray-100 p-6 shadow-sm space-y-6 h-fit">
          <h3 className="font-bold text-gray-900 text-base">Thông tin nhận hàng</h3>
          <form onSubmit={handleCheckout} className="space-y-4 text-xs">
            <div>
              <label className="text-gray-600 block mb-1">Họ tên người nhận *</label>
              <input
                type="text"
                required
                value={recipientName}
                onChange={(e) => setRecipientName(e.target.value)}
                className="w-full p-2.5 border border-gray-200 rounded-xl focus:outline-none focus:border-orange-500"
              />
            </div>
            <div>
              <label className="text-gray-600 block mb-1">Số điện thoại *</label>
              <input
                type="tel"
                required
                value={recipientPhone}
                onChange={(e) => setRecipientPhone(e.target.value)}
                className="w-full p-2.5 border border-gray-200 rounded-xl focus:outline-none focus:border-orange-500"
              />
            </div>
            <div>
              <label className="text-gray-600 block mb-1">Địa chỉ giao hàng *</label>
              <input
                type="text"
                required
                value={deliveryAddress}
                onChange={(e) => setDeliveryAddress(e.target.value)}
                className="w-full p-2.5 border border-gray-200 rounded-xl focus:outline-none focus:border-orange-500"
              />
            </div>
            <div>
              <label className="text-gray-600 block mb-1">Ghi chú cho bếp / tài xế</label>
              <textarea
                value={note}
                onChange={(e) => setNote(e.target.value)}
                placeholder="Ví dụ: Để nước dùng riêng, không lấy hành lá..."
                className="w-full p-2.5 border border-gray-200 rounded-xl focus:outline-none focus:border-orange-500"
                rows={2}
              />
            </div>

            {/* Price Summary */}
            <div className="pt-4 border-t border-gray-100 space-y-2 text-xs text-gray-600">
              <div className="flex justify-between">
                <span>Tiền món:</span>
                <span>{cart.total_amount.toLocaleString('vi-VN')} đ</span>
              </div>
              <div className="flex justify-between">
                <span>Phí giao hàng:</span>
                <span>{shippingFee === 0 ? 'Miễn phí (Đơn >= 150k)' : `${shippingFee.toLocaleString('vi-VN')} đ`}</span>
              </div>
              <div className="flex justify-between text-base font-bold text-gray-900 pt-2 border-t border-gray-100">
                <span>Tổng thanh toán:</span>
                <span className="text-orange-600">{finalTotal.toLocaleString('vi-VN')} đ</span>
              </div>
            </div>

            <button
              type="submit"
              disabled={loading}
              className="w-full bg-orange-600 hover:bg-orange-700 text-white font-bold py-3 rounded-xl shadow-md shadow-orange-600/20 text-sm transition-all"
            >
              {loading ? 'Đang tạo đơn hàng...' : 'Xác nhận đặt hàng (COD)'}
            </button>
          </form>
        </div>
      </div>
    </div>
  );
};

