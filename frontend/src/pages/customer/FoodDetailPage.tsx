import React, { useState, useEffect } from 'react';
import { useParams, useNavigate } from 'react-router-dom';
import api from '../../api/client';
import { FoodItem } from '../../types';
import { Star, Clock, AlertTriangle, ShieldCheck, Plus, ArrowLeft } from 'lucide-react';
import { useAuth } from '../../context/AuthContext';

export const FoodDetailPage: React.FC = () => {
  const { id } = useParams<{ id: string }>();
  const navigate = useNavigate();
  const { addToCart } = useAuth();
  const [food, setFood] = useState<FoodItem | null>(null);
  const [loading, setLoading] = useState(true);
  const [quantity, setQuantity] = useState(1);
  const [reviewComment, setReviewComment] = useState('');
  const [reviewRating, setReviewRating] = useState(5);

  useEffect(() => {
    if (id) {
      api.get(`/foods/${id}`)
        .then((res) => {
          setFood(res.data);
          setLoading(false);
        })
        .catch(() => {
          setLoading(false);
        });
    }
  }, [id]);

  const handleReviewSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!id || !reviewComment.trim()) return;
    try {
      await api.post(`/foods/${id}/reviews?rating=${reviewRating}&comment=${encodeURIComponent(reviewComment)}`);
      alert('Cảm ơn bạn đã gửi đánh giá món ăn!');
      setReviewComment('');
      const refreshed = await api.get(`/foods/${id}`);
      setFood(refreshed.data);
    } catch {
      alert('Vui lòng đăng nhập để đánh giá món ăn.');
    }
  };

  if (loading) return <div className="max-w-4xl mx-auto p-12 text-center text-gray-400">Đang tải thông tin món ăn...</div>;
  if (!food) return <div className="max-w-4xl mx-auto p-12 text-center text-gray-500">Không tìm thấy món ăn này.</div>;

  return (
    <div className="max-w-5xl mx-auto px-4 py-8 space-y-8">
      <button onClick={() => navigate(-1)} className="flex items-center gap-2 text-sm text-gray-500 hover:text-orange-600 transition-colors">
        <ArrowLeft className="w-4 h-4" /> Quay lại thực đơn
      </button>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-8 bg-white p-6 rounded-3xl border border-gray-100 shadow-sm">
        <div className="aspect-square rounded-2xl overflow-hidden bg-gray-100">
          <img src={food.image_url} alt={food.name} className="w-full h-full object-cover" />
        </div>

        <div className="flex flex-col justify-between space-y-6">
          <div className="space-y-3">
            <span className="text-xs font-semibold text-orange-600 bg-orange-50 px-2.5 py-1 rounded-full">
              {food.category_name}
            </span>
            <h1 className="text-2xl sm:text-3xl font-extrabold text-gray-900">{food.name}</h1>
            <div className="flex items-center gap-4 text-xs text-gray-500">
              <div className="flex items-center gap-1 text-amber-500 font-bold">
                <Star className="w-4 h-4 fill-current" /> {food.rating_avg} ({food.rating_count} đánh giá)
              </div>
              <div className="flex items-center gap-1">
                <Clock className="w-4 h-4" /> {food.preparation_time} phút
              </div>
              <span>Khẩu phần: {food.serving_size}</span>
            </div>

            <div className="text-2xl font-black text-orange-600 pt-2">
              {food.price.toLocaleString('vi-VN')} đ
            </div>
            <p className="text-sm text-gray-600 leading-relaxed">{food.description}</p>

            {/* Structured attributes */}
            <div className="pt-4 border-t border-gray-100 space-y-2 text-xs">
              <div className="flex items-center gap-2">
                <span className="font-semibold text-gray-700">Độ cay:</span>
                <span className="text-gray-600">{food.spicy_level_name || 'Không cay'}</span>
              </div>
              <div className="flex items-center gap-2">
                <span className="font-semibold text-gray-700">Nguyên liệu chính:</span>
                <span className="text-gray-600">{food.ingredients?.join(', ') || 'Đang cập nhật'}</span>
              </div>
              {food.allergens && food.allergens.length > 0 && (
                <div className="flex items-center gap-2 text-amber-700">
                  <AlertTriangle className="w-3.5 h-3.5 flex-shrink-0" />
                  <span>Chất gây dị ứng: {food.allergens.join(', ')}</span>
                </div>
              )}
            </div>
          </div>

          <div className="flex items-center gap-4 pt-4 border-t border-gray-100">
            <div className="flex items-center border border-gray-200 rounded-xl">
              <button onClick={() => setQuantity((q) => Math.max(1, q - 1))} className="px-3 py-2 text-gray-500 hover:text-orange-600">-</button>
              <span className="px-3 py-2 text-sm font-semibold">{quantity}</span>
              <button onClick={() => setQuantity((q) => q + 1)} className="px-3 py-2 text-gray-500 hover:text-orange-600">+</button>
            </div>
            <button
              onClick={() => food.is_available && addToCart(food.id, quantity)}
              disabled={!food.is_available}
              className="flex-1 bg-orange-600 hover:bg-orange-700 disabled:bg-gray-200 text-white font-bold py-3 px-6 rounded-xl flex items-center justify-center gap-2 transition-all shadow-md shadow-orange-600/20"
            >
              <Plus className="w-4 h-4" /> Thêm vào giỏ hàng
            </button>
          </div>
        </div>
      </div>

      {/* Reviews */}
      <div className="bg-white p-6 rounded-3xl border border-gray-100 shadow-sm space-y-4">
        <h3 className="text-lg font-bold text-gray-900">Đánh giá từ khách hàng</h3>
        <form onSubmit={handleReviewSubmit} className="space-y-3">
          <div className="flex items-center gap-2 text-xs">
            <span>Đánh giá sao:</span>
            {[1, 2, 3, 4, 5].map((s) => (
              <button key={s} type="button" onClick={() => setReviewRating(s)} className={`p-1 ${s <= reviewRating ? 'text-amber-500' : 'text-gray-300'}`}>
                ★
              </button>
            ))}
          </div>
          <textarea
            placeholder="Chia sẻ cảm nhận của bạn về hương vị món ăn..."
            value={reviewComment}
            onChange={(e) => setReviewComment(e.target.value)}
            className="w-full p-3 border border-gray-200 rounded-xl text-sm focus:outline-none focus:border-orange-500"
            rows={2}
          />
          <button type="submit" className="bg-gray-900 hover:bg-black text-white text-xs font-semibold px-4 py-2 rounded-xl">
            Gửi đánh giá
          </button>
        </form>
      </div>
    </div>
  );
};

