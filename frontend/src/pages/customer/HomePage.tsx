import React, { useState, useEffect } from 'react';
import { Link } from 'react-router-dom';
import api from '../../api/client';
import { FoodItem } from '../../types';
import { FoodCard } from '../../components/FoodCard';
import { MessageSquare, Sparkles, ChefHat, ShieldCheck, ArrowRight } from 'lucide-react';

export const HomePage: React.FC = () => {
  const [featuredFoods, setFeaturedFoods] = useState<FoodItem[]>([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    api.get('/foods?sort_by=popular')
      .then((res) => {
        setFeaturedFoods(res.data.slice(0, 8));
        setLoading(false);
      })
      .catch((err) => {
        console.error(err);
        setLoading(false);
      });
  }, []);

  return (
    <div className="space-y-16 pb-16">
      {/* Hero Section */}
      <section className="relative overflow-hidden bg-gradient-to-b from-orange-50/80 via-white to-transparent pt-12 pb-20">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-12 items-center">
            <div className="space-y-6 text-left">
              <div className="inline-flex items-center gap-2 bg-orange-100 text-orange-700 text-xs font-bold px-3.5 py-1.5 rounded-full">
                <Sparkles className="w-4 h-4" /> Ứng dụng NLP & AI Độc Quyền
              </div>
              <h1 className="text-4xl sm:text-5xl font-extrabold text-gray-900 tracking-tight leading-[1.15]">
                Tư vấn món ăn thông minh cùng <span className="text-orange-600">SmartFood AI</span>
              </h1>
              <p className="text-base text-gray-600 leading-relaxed max-w-xl">
                Trải nghiệm website nhà hàng thế hệ mới: trò chuyện tự nhiên với AI Chatbot để tra cứu thực đơn, tư vấn combo theo ngân sách, lọc độ cay, tìm món nước/món khô và đặt món trực tiếp qua hội thoại.
              </p>
              <div className="flex flex-wrap items-center gap-4 pt-2">
                <Link to="/chat" className="flex items-center gap-2 bg-orange-600 hover:bg-orange-700 text-white font-semibold px-6 py-3.5 rounded-2xl shadow-lg shadow-orange-600/25 transition-all">
                  <MessageSquare className="w-5 h-5" /> Trò chuyện với AI Chatbot
                </Link>
                <Link to="/menu" className="flex items-center gap-2 bg-white hover:bg-gray-50 text-gray-800 font-semibold px-6 py-3.5 rounded-2xl border border-gray-200 transition-all">
                  Xem thực đơn <ArrowRight className="w-4 h-4" />
                </Link>
              </div>

              {/* Badges */}
              <div className="pt-6 border-t border-gray-100 grid grid-cols-3 gap-4 text-xs text-gray-500">
                <div className="flex items-center gap-2">
                  <ChefHat className="w-4 h-4 text-orange-600" />
                  <span>50+ Món ăn Việt</span>
                </div>
                <div className="flex items-center gap-2">
                  <ShieldCheck className="w-4 h-4 text-green-600" />
                  <span>Minh bạch dị ứng</span>
                </div>
                <div className="flex items-center gap-2">
                  <Sparkles className="w-4 h-4 text-amber-500" />
                  <span>Local NLP / RAG</span>
                </div>
              </div>
            </div>

            <div className="relative">
              <div className="aspect-[4/3] rounded-3xl overflow-hidden shadow-2xl border-4 border-white">
                <img
                  src="https://images.unsplash.com/photo-1582878826629-29b7ad1cdc43?w=1000&auto=format&fit=crop&q=80"
                  alt="Ẩm thực Việt Nam"
                  className="w-full h-full object-cover"
                />
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Featured Foods */}
      <section className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        <div className="flex items-center justify-between mb-8">
          <div>
            <h2 className="text-2xl font-bold text-gray-900">Món ăn nổi bật & Yêu thích</h2>
            <p className="text-sm text-gray-500 mt-1">Các món ăn được thực khách lựa chọn nhiều nhất tại SmartFood AI</p>
          </div>
          <Link to="/menu" className="text-sm font-semibold text-orange-600 hover:text-orange-700 flex items-center gap-1">
            Xem tất cả <ArrowRight className="w-4 h-4" />
          </Link>
        </div>

        {loading ? (
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-6">
            {[...Array(4)].map((_, i) => (
              <div key={i} className="h-72 bg-gray-100 rounded-2xl animate-pulse" />
            ))}
          </div>
        ) : (
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-6">
            {featuredFoods.map((f) => (
              <FoodCard key={f.id} food={f} />
            ))}
          </div>
        )}
      </section>
    </div>
  );
};

