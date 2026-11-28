import React from 'react';
import { FoodItem } from '../types';
import { Star, Clock, AlertTriangle, Plus } from 'lucide-react';
import { useAuth } from '../context/AuthContext';
import { Link } from 'react-router-dom';

export const FoodCard: React.FC<{ food: FoodItem }> = ({ food }) => {
  const { addToCart } = useAuth();

  return (
    <div className="bg-white rounded-2xl border border-gray-100 overflow-hidden shadow-sm hover:shadow-md transition-all flex flex-col group">
      <Link to={`/menu/${food.id}`} className="relative h-48 overflow-hidden bg-gray-100 block">
        <img
          src={food.image_url}
          alt={food.name}
          className="w-full h-full object-cover group-hover:scale-105 transition-transform duration-500"
          loading="lazy"
        />
        <div className="absolute top-3 left-3 flex flex-wrap gap-1.5">
          {food.food_style === 'SOUP' && (
            <span className="bg-blue-600/90 backdrop-blur-sm text-white text-[11px] font-semibold px-2 py-0.5 rounded-full">
              Món nước
            </span>
          )}
          {food.food_style === 'DRINK' && (
            <span className="bg-cyan-600/90 backdrop-blur-sm text-white text-[11px] font-semibold px-2 py-0.5 rounded-full">
              Đồ uống
            </span>
          )}
          {food.food_style === 'DESSERT' && (
            <span className="bg-pink-600/90 backdrop-blur-sm text-white text-[11px] font-semibold px-2 py-0.5 rounded-full">
              Tráng miệng
            </span>
          )}
          {food.diet_type === 'VEGAN' && (
            <span className="bg-green-600/90 backdrop-blur-sm text-white text-[11px] font-semibold px-2 py-0.5 rounded-full">
              Thuần chay
            </span>
          )}
          {food.diet_type === 'VEGETARIAN' && (
            <span className="bg-emerald-600/90 backdrop-blur-sm text-white text-[11px] font-semibold px-2 py-0.5 rounded-full">
              Món chay
            </span>
          )}
          {!food.is_available && (
            <span className="bg-red-600/90 backdrop-blur-sm text-white text-[11px] font-semibold px-2 py-0.5 rounded-full">
              Tạm hết
            </span>
          )}
        </div>
      </Link>

      <div className="p-4 flex-1 flex flex-col justify-between">
        <div>
          <div className="flex items-center justify-between text-xs text-gray-500 mb-1">
            <span>{food.category_name}</span>
            <div className="flex items-center gap-1 text-amber-500 font-semibold">
              <Star className="w-3.5 h-3.5 fill-current" />
              <span>{food.rating_avg}</span>
            </div>
          </div>
          <Link to={`/menu/${food.id}`} className="font-bold text-gray-900 group-hover:text-orange-600 transition-colors line-clamp-1">
            {food.name}
          </Link>
          <p className="text-xs text-gray-500 line-clamp-2 mt-1">
            {food.description}
          </p>
        </div>

        <div className="mt-4 pt-3 border-t border-gray-50 flex items-center justify-between">
          <div>
            <span className="text-xs text-gray-400">Giá chỉ từ</span>
            <div className="text-base font-bold text-orange-600">
              {food.price.toLocaleString('vi-VN')} đ
            </div>
          </div>

          <button
            onClick={() => food.is_available && addToCart(food.id, 1)}
            disabled={!food.is_available}
            className={`p-2.5 rounded-xl flex items-center justify-center transition-all ${
              food.is_available
                ? 'bg-orange-50 text-orange-600 hover:bg-orange-600 hover:text-white'
                : 'bg-gray-100 text-gray-400 cursor-not-allowed'
            }`}
            title="Thêm vào giỏ hàng"
          >
            <Plus className="w-4 h-4" />
          </button>
        </div>
      </div>
    </div>
  );
};

