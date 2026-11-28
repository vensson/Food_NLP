import React, { useState, useEffect } from 'react';
import api from '../../api/client';
import { FoodItem, FoodCategory } from '../../types';
import { FoodCard } from '../../components/FoodCard';
import { Search, Filter, SlidersHorizontal } from 'lucide-react';

export const MenuPage: React.FC = () => {
  const [foods, setFoods] = useState<FoodItem[]>([]);
  const [categories, setCategories] = useState<FoodCategory[]>([]);
  const [selectedCategory, setSelectedCategory] = useState<string>('');
  const [selectedItemType, setSelectedItemType] = useState<string>('');
  const [selectedStyle, setSelectedStyle] = useState<string>('');
  const [selectedDiet, setSelectedDiet] = useState<string>('');
  const [selectedSpicy, setSelectedSpicy] = useState<string>('');
  const [searchKeyword, setSearchKeyword] = useState<string>('');
  const [sortBy, setSortBy] = useState<string>('popular');
  const [loading, setLoading] = useState<boolean>(true);

  useEffect(() => {
    api.get('/foods/categories').then((res) => setCategories(res.data));
  }, []);

  const fetchFoods = () => {
    setLoading(true);
    const params = new URLSearchParams();
    if (selectedCategory) params.append('category_slug', selectedCategory);
    if (selectedItemType) params.append('item_type', selectedItemType);
    if (selectedStyle) params.append('food_style', selectedStyle);
    if (selectedDiet) params.append('diet', selectedDiet);
    if (selectedSpicy) params.append('spicy_level', selectedSpicy);
    if (searchKeyword) params.append('keyword', searchKeyword);
    params.append('sort_by', sortBy);

    api.get(`/foods?${params.toString()}`).then((res) => {
      setFoods(res.data);
      setLoading(false);
    });
  };

  useEffect(() => {
    fetchFoods();
  }, [selectedCategory, selectedItemType, selectedStyle, selectedDiet, selectedSpicy, sortBy]);

  const handleSearchSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    fetchFoods();
  };

  return (
    <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8 space-y-8">
      {/* Search & Header */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div>
          <h1 className="text-3xl font-bold text-gray-900">Thực đơn nhà hàng</h1>
          <p className="text-sm text-gray-500 mt-1">Khám phá các món ăn truyền thống và hiện đại chuẩn vị</p>
        </div>

        <form onSubmit={handleSearchSubmit} className="relative w-full md:w-80">
          <input
            type="text"
            placeholder="Tìm theo tên món hoặc nguyên liệu..."
            value={searchKeyword}
            onChange={(e) => setSearchKeyword(e.target.value)}
            className="w-full pl-10 pr-4 py-2.5 rounded-2xl border border-gray-200 focus:outline-none focus:border-orange-500 focus:ring-1 focus:ring-orange-500 text-sm"
          />
          <Search className="w-4 h-4 text-gray-400 absolute left-3.5 top-3" />
        </form>
      </div>

      {/* Filter Tabs */}
      <div className="bg-white p-4 rounded-2xl border border-gray-100 shadow-sm space-y-4">
        {/* Food vs Drink quick separation tabs */}
        <div className="flex items-center gap-2">
          {[
            { value: '', label: 'Tất cả (Món ăn & Đồ uống)' },
            { value: 'FOOD', label: 'Thức ăn' },
            { value: 'DRINK', label: 'Đồ uống / Giải khát' },
          ].map((tab) => (
            <button
              key={tab.value || 'all'}
              onClick={() => {
                setSelectedItemType(tab.value);
                if (tab.value === 'DRINK') {
                  setSelectedCategory('thuc-uong-tra');
                  setSelectedStyle('');
                } else if (selectedCategory === 'thuc-uong-tra') {
                  setSelectedCategory('');
                }
              }}
              className={`px-4 py-1.5 rounded-xl text-xs font-semibold transition-all ${
                selectedItemType === tab.value
                  ? 'bg-gray-900 text-white'
                  : 'bg-gray-100 text-gray-600 hover:bg-gray-200'
              }`}
            >
              {tab.label}
            </button>
          ))}
        </div>

        {/* Categories Bar */}
        <div className="flex items-center gap-2 overflow-x-auto pb-1 scrollbar-none">
          <button
            onClick={() => setSelectedCategory('')}
            className={`px-4 py-2 rounded-xl text-xs font-semibold whitespace-nowrap transition-all ${
              selectedCategory === '' ? 'bg-orange-600 text-white' : 'bg-gray-100 text-gray-600 hover:bg-gray-200'
            }`}
          >
            Tất cả danh mục
          </button>
          {categories.map((c) => (
            <button
              key={c.id}
              onClick={() => setSelectedCategory(c.slug)}
              className={`px-4 py-2 rounded-xl text-xs font-semibold whitespace-nowrap transition-all ${
                selectedCategory === c.slug ? 'bg-orange-600 text-white' : 'bg-gray-100 text-gray-600 hover:bg-gray-200'
              }`}
            >
              {c.name}
            </button>
          ))}
        </div>

        {/* Detailed Filters */}
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 pt-3 border-t border-gray-100 text-xs">
          <div>
            <label className="text-gray-500 block mb-1">Loại món:</label>
            <select
              value={selectedStyle}
              onChange={(e) => setSelectedStyle(e.target.value)}
              className="w-full bg-gray-50 border border-gray-200 rounded-xl px-3 py-2 text-xs focus:outline-none"
            >
              <option value="">Tất cả kiểu món</option>
              <option value="SOUP">Món nước / Canh</option>
              <option value="DRY">Món khô / Cơm / Bánh mì</option>
              <option value="MIXED">Món trộn / Sốt</option>
              <option value="DESSERT">Tráng miệng / Chè</option>
              <option value="DRINK">Đồ uống / Giải khát</option>
            </select>
          </div>

          <div>
            <label className="text-gray-500 block mb-1">Chế độ ăn:</label>
            <select
              value={selectedDiet}
              onChange={(e) => setSelectedDiet(e.target.value)}
              className="w-full bg-gray-50 border border-gray-200 rounded-xl px-3 py-2 text-xs focus:outline-none"
            >
              <option value="">Tất cả (Chay & Mặn)</option>
              <option value="VEGAN">Thuần chay (Vegan)</option>
              <option value="VEGETARIAN">Món chay</option>
              <option value="NON_VEGETARIAN">Món mặn</option>
            </select>
          </div>

          <div>
            <label className="text-gray-500 block mb-1">Độ cay:</label>
            <select
              value={selectedSpicy}
              onChange={(e) => setSelectedSpicy(e.target.value)}
              className="w-full bg-gray-50 border border-gray-200 rounded-xl px-3 py-2 text-xs focus:outline-none"
            >
              <option value="">Tất cả cấp độ cay</option>
              <option value="NONE">Không cay (None)</option>
              <option value="MILD">Cay nhẹ (Mild)</option>
              <option value="MEDIUM">Cay vừa (Medium)</option>
              <option value="HOT">Cay nồng (Hot)</option>
            </select>
          </div>

          <div>
            <label className="text-gray-500 block mb-1">Sắp xếp:</label>
            <select
              value={sortBy}
              onChange={(e) => setSortBy(e.target.value)}
              className="w-full bg-gray-50 border border-gray-200 rounded-xl px-3 py-2 text-xs focus:outline-none"
            >
              <option value="popular">Phổ biến nhất</option>
              <option value="price_asc">Giá tăng dần</option>
              <option value="price_desc">Giá giảm dần</option>
              <option value="rating">Đánh giá cao nhất</option>
            </select>
          </div>
        </div>
      </div>

      {/* Grid of Dishes */}
      {loading ? (
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-6">
          {[...Array(8)].map((_, i) => (
            <div key={i} className="h-72 bg-gray-100 rounded-2xl animate-pulse" />
          ))}
        </div>
      ) : foods.length === 0 ? (
        <div className="bg-white rounded-2xl p-12 text-center text-gray-500 border border-gray-100">
          <p className="text-base font-semibold">Không tìm thấy món ăn nào phù hợp với bộ lọc.</p>
          <p className="text-xs text-gray-400 mt-1">Quý khách vui lòng thử bỏ bớt điều kiện lọc hoặc đổi từ khóa tìm kiếm.</p>
        </div>
      ) : (
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-6">
          {foods.map((food) => (
            <FoodCard key={food.id} food={food} />
          ))}
        </div>
      )}
    </div>
  );
};

